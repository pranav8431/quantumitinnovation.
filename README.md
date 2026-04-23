# GAN Pipeline Deliverables

This repository now contains a complete, script-based GAN workflow extracted and cleaned from the notebook pipeline.

## Deliverables

- `gan_pipeline.py`: End-to-end DCGAN training and evaluation script.
- `README.md`: Documentation for setup, architecture, training, and evaluation.
- Existing run artifacts from your notebook:
  - `final_generated.png`
  - `training_progression.png`
  - `loss_curves.png`
  - `generator_final.pth`

## 1) Instructions To Run The Code

### Prerequisites

- Python 3.9+
- A project virtual environment (recommended)
- PyTorch compatible with your CUDA/CPU setup

### Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision matplotlib numpy pillow scipy tqdm
```

### Dataset

Expected layout:

```text
anime_data/
  images/
    *.jpg / *.png / *.jpeg
```

If the dataset is already extracted, keep the default path `anime_data/images`.

Optional: download via Kaggle CLI (requires `kaggle` configured with your own credentials):

```bash
python gan_pipeline.py --download-kaggle
```

### Train + Generate + Save Models

```bash
python gan_pipeline.py
```

### Useful Variants

```bash
# Short smoke run
python gan_pipeline.py --epochs 1 --batch-size 32

# Compute Inception Score at the end
python gan_pipeline.py --compute-inception

# Custom dataset path
python gan_pipeline.py --data-dir /path/to/images
```

---

## 2) GAN Architecture Description

The script uses a **DCGAN-style** adversarial setup.

### Generator (`G`)

- Input latent vector: `z ~ N(0, I)`, shape `(latent_dim, 1, 1)`
- Progressive upsampling with `ConvTranspose2d` blocks:
  - `latent_dim -> ngf*8 -> ngf*4 -> ngf*2 -> ngf -> 3`
- Activations:
  - `ReLU` after each upsampling block
  - `Tanh` at output
- Output image size: `64 x 64 x 3`

### Discriminator (`D`)

- Input image size: `64 x 64 x 3`
- Progressive downsampling with `Conv2d` blocks:
  - `3 -> ndf -> ndf*2 -> ndf*4 -> ndf*8 -> 1`
- Activations:
  - `LeakyReLU(0.2)` in hidden layers
  - `Sigmoid` at output for real/fake probability

### Initialization And Optimization

- DCGAN weight initialization:
  - Convs: Normal(0, 0.02)
  - BatchNorm: weight Normal(1, 0.02), bias 0
- Loss: Binary Cross Entropy (BCE)
- Optimizers: Adam for both `G` and `D`
  - Learning rate: `2e-4`
  - Betas: `(0.5, 0.999)`

---

## 3) Training Process Explanation

For each training iteration:

1. **Update Discriminator**
- Train on real images with label `1`.
- Train on generated images with label `0`.
- Total discriminator loss: `L_D = L_D_real + L_D_fake`.

2. **Update Generator**
- Generate fake images from new noise.
- Pass fake images through `D`.
- Train `G` to make `D(fake)` approach `1`.

3. **Logging + Sampling**
- Losses are tracked each iteration.
- Image grids are saved every `sample_interval` steps.
- Checkpoints are saved every `checkpoint_interval` epochs.

Key defaults from the notebook pipeline:

- Epochs: `50`
- Batch size: `128`
- Image size: `64`
- Latent dimension: `128`

---

## 4) Evaluation Results And Analysis

The current workspace already includes generated artifacts from your notebook run.

### Qualitative Results

From `training_progression.png`:

- **Early training**: pure noise, no structure.
- **Mid training**: face structure appears quickly (eyes, hair contours, color blocks).
- **Late training**: coherent anime portraits with stable composition and diverse color/hair styles.

From `final_generated.png`:

- Most samples are recognizable anime faces.
- Global composition is stable (frontal faces, centered framing).
- Diversity exists in hair color/style and facial details.

### Loss Behavior

From `loss_curves.png`:

- Generator loss is high/volatile early, then settles into a noisy but bounded regime.
- Discriminator loss stays low on average with periodic spikes.
- This pattern is typical of adversarial training where `G` and `D` continuously rebalance rather than converge monotonically.

### Overall Assessment

- The model learned the target distribution well enough to produce visually plausible anime faces.
- Training appears stable enough for this dataset/model scale.
- Some artifacts/repetitions remain, which is common for baseline DCGAN.

### Suggested Next Improvements

- Add label smoothing and/or one-sided label noise for discriminator robustness.
- Add spectral normalization in `D`.
- Use FID in addition to Inception Score for stronger quantitative evaluation.
- Train at higher resolution (e.g., 128x128) with progressive or residual blocks.
