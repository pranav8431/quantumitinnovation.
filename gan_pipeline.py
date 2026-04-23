import argparse
import os
import random
import subprocess
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from scipy.stats import entropy
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import Inception_V3_Weights, inception_v3
from torchvision.utils import make_grid, save_image
from tqdm import tqdm


class AnimeFaceDataset(Dataset):
    def __init__(self, folder: Path, transform=None):
        self.paths = [
            folder / f
            for f in os.listdir(folder)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, 0


class Generator(nn.Module):
    def __init__(self, latent_dim=128, ngf=64, nc=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, ngf * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),
            nn.ConvTranspose2d(ngf * 8, ngf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),
            nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),
            nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),
            nn.ConvTranspose2d(ngf, nc, 4, 2, 1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z):
        return self.net(z)


class Discriminator(nn.Module):
    def __init__(self, ndf=64, nc=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(nc, ndf, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf * 4, ndf * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf * 8, 1, 4, 1, 0, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x).view(-1)


def weights_init(module):
    classname = module.__class__.__name__
    if "Conv" in classname:
        nn.init.normal_(module.weight.data, 0.0, 0.02)
    elif "BatchNorm" in classname:
        nn.init.normal_(module.weight.data, 1.0, 0.02)
        nn.init.constant_(module.bias.data, 0)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def maybe_download_dataset(data_root: Path, kaggle_dataset: str):
    images_dir = data_root / "images"
    if images_dir.exists() and any(images_dir.iterdir()):
        return

    if subprocess.run(["which", "kaggle"], capture_output=True).returncode != 0:
        raise RuntimeError(
            "Dataset not found and Kaggle CLI is not installed. "
            "Install kaggle or provide --data-dir pointing to extracted images."
        )

    zip_name = f"{kaggle_dataset.split('/')[-1]}.zip"
    subprocess.run(["kaggle", "datasets", "download", "-d", kaggle_dataset], check=True)
    data_root.mkdir(parents=True, exist_ok=True)
    subprocess.run(["unzip", "-q", zip_name, "-d", str(data_root)], check=True)


def make_dataloader(data_dir: Path, image_size: int, batch_size: int, num_workers: int) -> DataLoader:
    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )

    dataset = AnimeFaceDataset(data_dir, transform=transform)
    if len(dataset) == 0:
        raise RuntimeError(f"No image files found in: {data_dir}")

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )
    print(f"Dataset size : {len(dataset):,} images")
    print(f"Batches/epoch: {len(loader)}")
    return loader


def train(args, dataloader, device, generator, discriminator):
    criterion = nn.BCELoss()
    opt_g = optim.Adam(generator.parameters(), lr=args.lr_g, betas=(args.beta1, args.beta2))
    opt_d = optim.Adam(discriminator.parameters(), lr=args.lr_d, betas=(args.beta1, args.beta2))

    fixed_noise = torch.randn(64, args.latent_dim, 1, 1, device=device)
    real_label, fake_label = 1.0, 0.0

    output_images = Path(args.output_dir)
    checkpoint_dir = Path(args.checkpoint_dir)
    output_images.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    g_losses, d_losses, img_list = [], [], []
    iters = 0

    print("Starting Training...")
    for epoch in range(args.epochs):
        for i, (real_imgs, _) in enumerate(tqdm(dataloader, desc=f"Epoch {epoch + 1}/{args.epochs}")):
            real_imgs = real_imgs.to(device)
            b_size = real_imgs.size(0)

            discriminator.zero_grad()
            label = torch.full((b_size,), real_label, dtype=torch.float, device=device)
            output = discriminator(real_imgs)
            loss_d_real = criterion(output, label)
            loss_d_real.backward()
            d_x = output.mean().item()

            noise = torch.randn(b_size, args.latent_dim, 1, 1, device=device)
            fake = generator(noise)
            label.fill_(fake_label)
            output = discriminator(fake.detach())
            loss_d_fake = criterion(output, label)
            loss_d_fake.backward()
            d_g_z1 = output.mean().item()

            loss_d = loss_d_real + loss_d_fake
            opt_d.step()

            generator.zero_grad()
            label.fill_(real_label)
            output = discriminator(fake)
            loss_g = criterion(output, label)
            loss_g.backward()
            d_g_z2 = output.mean().item()
            opt_g.step()

            g_losses.append(loss_g.item())
            d_losses.append(loss_d.item())

            if iters % 100 == 0:
                print(
                    f"[{epoch + 1}/{args.epochs}][{i}/{len(dataloader)}] "
                    f"Loss_D: {loss_d.item():.4f}  Loss_G: {loss_g.item():.4f}  "
                    f"D(x): {d_x:.4f}  D(G(z)): {d_g_z1:.4f}/{d_g_z2:.4f}"
                )

            if iters % args.sample_interval == 0:
                with torch.no_grad():
                    fake_sample = generator(fixed_noise).detach().cpu()
                grid = make_grid(fake_sample, padding=2, normalize=True)
                img_list.append(grid)
                save_image(grid, output_images / f"fake_iter_{iters:06d}.png")

            iters += 1

        if (epoch + 1) % args.checkpoint_interval == 0:
            torch.save(generator.state_dict(), checkpoint_dir / f"G_epoch_{epoch + 1}.pth")
            torch.save(discriminator.state_dict(), checkpoint_dir / f"D_epoch_{epoch + 1}.pth")
            print(f"Checkpoint saved at epoch {epoch + 1}")

    print("Training complete!")
    return g_losses, d_losses, img_list


def plot_losses(g_losses: List[float], d_losses: List[float], out_path: Path):
    plt.figure(figsize=(12, 5))
    plt.title("Generator and Discriminator Loss During Training")
    plt.plot(g_losses, label="Generator", alpha=0.7, linewidth=0.8)
    plt.plot(d_losses, label="Discriminator", alpha=0.7, linewidth=0.8)
    plt.xlabel("Iterations")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_progress_images(img_list: List[torch.Tensor], final_path: Path, progression_path: Path):
    if not img_list:
        return

    plt.figure(figsize=(10, 10))
    plt.axis("off")
    plt.title("Generated Anime Faces (Final)")
    plt.imshow(np.transpose(img_list[-1], (1, 2, 0)))
    plt.savefig(final_path, dpi=150)
    plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    checkpoints_idx = [0, len(img_list) // 2, -1]
    titles = ["Early Training", "Mid Training", "Late Training"]
    for ax, idx, title in zip(axes, checkpoints_idx, titles):
        ax.axis("off")
        ax.set_title(title)
        ax.imshow(np.transpose(img_list[idx], (1, 2, 0)))
    plt.tight_layout()
    plt.savefig(progression_path, dpi=150)
    plt.close(fig)


def generate_faces(generator, latent_dim: int, device, out_path: Path, num_faces: int = 64):
    generator.eval()
    with torch.no_grad():
        noise = torch.randn(num_faces, latent_dim, 1, 1, device=device)
        fakes = generator(noise).cpu()

    plt.figure(figsize=(10, 10))
    plt.axis("off")
    plt.title(f"{num_faces} Newly Generated Anime Faces")
    plt.imshow(np.transpose(make_grid(fakes, padding=2, normalize=True), (1, 2, 0)))
    plt.savefig(out_path, dpi=150)
    plt.close()
    generator.train()


def compute_inception_score(generator, latent_dim: int, device, n_images=500, batch_size=50, splits=10) -> Tuple[float, float]:
    weights = Inception_V3_Weights.DEFAULT
    inception = inception_v3(weights=weights, transform_input=False).to(device)
    inception.eval()

    preds = []
    generator.eval()
    with torch.no_grad():
        for _ in range(n_images // batch_size):
            noise = torch.randn(batch_size, latent_dim, 1, 1, device=device)
            imgs = generator(noise)
            imgs = (imgs + 1.0) / 2.0
            imgs = torch.nn.functional.interpolate(imgs, size=(299, 299), mode="bilinear", align_corners=False)
            logits = inception(imgs)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds.append(probs)

    preds = np.concatenate(preds, axis=0)
    scores = []
    for k in range(splits):
        part = preds[k * (n_images // splits) : (k + 1) * (n_images // splits)]
        py = np.mean(part, axis=0)
        kl = [entropy(p, py) for p in part]
        scores.append(np.exp(np.mean(kl)))

    generator.train()
    return float(np.mean(scores)), float(np.std(scores))


def parse_args():
    parser = argparse.ArgumentParser(description="DCGAN training pipeline for anime face generation")
    parser.add_argument("--data-dir", type=str, default="anime_data/images", help="Path to extracted image folder")
    parser.add_argument("--download-kaggle", action="store_true", help="Download dataset from Kaggle if missing")
    parser.add_argument("--kaggle-dataset", type=str, default="splcher/animefacedataset")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--lr-g", type=float, default=2e-4)
    parser.add_argument("--lr-d", type=float, default=2e-4)
    parser.add_argument("--beta1", type=float, default=0.5)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--ngf", type=int, default=64)
    parser.add_argument("--ndf", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--sample-interval", type=int, default=500)
    parser.add_argument("--checkpoint-interval", type=int, default=10)
    parser.add_argument("--output-dir", type=str, default="output_images")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--compute-inception", action="store_true", help="Compute Inception Score after training")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("PyTorch version:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    print("Using device:", device)

    data_dir = Path(args.data_dir)
    if args.download_kaggle and not data_dir.exists():
        maybe_download_dataset(data_dir.parent, args.kaggle_dataset)

    if not data_dir.exists():
        raise RuntimeError(
            f"Data directory not found: {data_dir}. "
            "Extract dataset there, or run with --download-kaggle."
        )

    dataloader = make_dataloader(data_dir, args.image_size, args.batch_size, args.num_workers)

    generator = Generator(args.latent_dim, args.ngf, 3).to(device)
    discriminator = Discriminator(args.ndf, 3).to(device)
    generator.apply(weights_init)
    discriminator.apply(weights_init)

    print(f"Generator parameters  : {sum(p.numel() for p in generator.parameters()):,}")
    print(f"Discriminator parameters: {sum(p.numel() for p in discriminator.parameters()):,}")

    g_losses, d_losses, img_list = train(args, dataloader, device, generator, discriminator)

    plot_losses(g_losses, d_losses, Path("loss_curves.png"))
    save_progress_images(img_list, Path("final_generated.png"), Path("training_progression.png"))
    generate_faces(generator, args.latent_dim, device, Path("new_faces.png"), num_faces=64)

    if args.compute_inception:
        print("Computing Inception Score (this may take a minute)...")
        is_mean, is_std = compute_inception_score(generator, args.latent_dim, device)
        print(f"Inception Score: {is_mean:.4f} +/- {is_std:.4f}")

    torch.save(generator.state_dict(), "generator_final.pth")
    torch.save(discriminator.state_dict(), "discriminator_final.pth")
    print("Final models saved.")


if __name__ == "__main__":
    main()
