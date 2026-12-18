# MicroFlowDiT

A small text-to-image **Diffusion Transformer (DiT)** trained with **rectified flow matching**. It works in the latent space of the Stable Diffusion VAE and is conditioned on CLIP text embeddings.

It makes 256×256 images. The full pipeline is in this repo: downloading a dataset, pre-encoding it, training, and sampling. It is small enough to train on a single consumer GPU.

```
prompt ──► CLIP ViT-L/14 text encoder ──► 77×768 tokens ─┐
                                                         ▼ cross-attention
noise (4×32×32) ──► MicroFlowDiT (12 blocks, ~180M params) ──► velocity
        ▲                                                │
        └──────── Heun ODE solver, t: 0 → 1 ◄────────────┘
                              │
                              ▼
                 SD VAE decoder ──► 256×256 RGB image
```

---

## Samples

Each GIF shows one generation from pure noise (t = 0) to the final image (t = 1), made with `generate_images.py -s` (steps=80, cfg=5.0). The caption is the prompt. 

<table>
  <tr>
    <td align="center" width="33%"><img src="generated/A_sunny_street_in_the_summer_20261218_094733.gif" width="256" alt="A sunny street in the summer"><br><sub><i>A sunny street in the summer</i></sub></td>
    <td align="center" width="33%"><img src="generated/A_dark_street_on_a_snowy_winter_20261218_094806.gif" width="256" alt="A dark street on a snowy winter"><br><sub><i>A dark street on a snowy winter</i></sub></td>
    <td align="center" width="33%"><img src="generated/A_bright_night_street_with_christmas_lights_20261218_094854.gif" width="256" alt="A bright night street with christmas lights"><br><sub><i>A bright night street with christmas lights</i></sub></td>
  </tr>
  <tr>
    <td align="center" width="33%"><img src="generated/very_plain_old_street_during_the_day_20261218_094944.gif" width="256" alt="Very plain old street during the day"><br><sub><i>Very plain old street during the day</i></sub></td>
    <td align="center" width="33%"><img src="generated/A_food_market_on_a_rainy_day_20261218_095418.gif" width="256" alt="A food market on a rainy day"><br><sub><i>A food market on a rainy day</i></sub></td>
    <td align="center" width="33%"><img src="generated/A_mediterranean_view_20261218_095718.gif" width="256" alt="A mediterranean view"><br><sub><i>A mediterranean view</i></sub></td>
  </tr>
  <tr>
    <td align="center" width="33%"><img src="generated/mountain_peaks_on_a_sunny_day_20261218_095126.gif" width="256" alt="Mountain peaks on a sunny day"><br><sub><i>Mountain peaks on a sunny day</i></sub></td>
    <td align="center" width="33%"><img src="generated/mountain_peaks_with_a_waterfall_on_a_sunny_day_20261218_095202.gif" width="256" alt="Mountain peaks with a waterfall on a sunny day"><br><sub><i>Mountain peaks with a waterfall on a sunny day</i></sub></td>
    <td align="center" width="33%"><img src="generated/A_mysterious_magical_mountain_view_with_christmas__20261218_095833.gif" width="256" alt="A mysterious magical mountain view with christmas …"><br><sub><i>A mysterious magical mountain view with christmas …</i></sub></td>
  </tr>
  <tr>
    <td align="center" width="33%"><img src="generated/A_floating_island_in_the_sky_20261218_095238.gif" width="256" alt="A floating island in the sky"><br><sub><i>A floating island in the sky</i></sub></td>
    <td align="center" width="33%"><img src="generated/A_floating_sky_castle_on_an_island_in_the_sky_20261218_095302.gif" width="256" alt="A floating sky castle on an island in the sky"><br><sub><i>A floating sky castle on an island in the sky</i></sub></td>
    <td align="center" width="33%"><img src="generated/ship_at_sea_during_a_thunderstorm_20261218_095534.gif" width="256" alt="Ship at sea during a thunderstorm"><br><sub><i>Ship at sea during a thunderstorm</i></sub></td>
  </tr>
</table>

---

## Training run

The sample model was trained from scratch on **1M image–caption pairs** (256×256) from `brivangl/midjourney-v6-llava`.

| | |
|---|---|
| **Optimizer steps** | **280,000** |
| **Epochs** | **35** (≈ 7,812 steps per epoch) |
| **Batch size** | 16 × 8 gradient accumulation = **128 effective** |
| **Images seen** | ≈ 35.8M (280k steps × 128) |
| **Training time** | **≈ 49 hours** of GPU time |
| **Throughput** | ≈ 1.6 optimizer steps/s (≈ 200 images/s) |
| **Final loss** | train ≈ 0.80, fixed-batch validation ≈ 0.78 (started at ≈ 1.04) |

<details>
<summary><b>Training hardware</b></summary>

| | |
|---|---|
| **GPU** | NVIDIA RTX 5070 (12GB VRAM) |
| **CPU** | AMD 9800X3D |
| **RAM** | 32GB DDR5 RAM @ 6000 |
| **Storage** | NVME SSD |
| **OS** | LINUX FEDORA |
| **Software** | Python 3.11, PyTorch TODO, CUDA TODO |

</details>

---

## Contents

- [Samples](#samples)
- [Features](#features)
- [Project structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Pipeline in detail](#pipeline-in-detail)
  - [1. Download the dataset](#1-download-the-dataset)
  - [2. Pre-encode to latents](#2-pre-encode-images-and-captions-to-latents)
  - [3. Check the encoded data](#3-optional-check-the-encoded-data)
  - [4. Train](#4-train)
  - [5. Generate images](#5-generate-images)
  - [6. Compare checkpoints](#6-compare-checkpoints-across-epochs)
- [Model architecture](#model-architecture)
- [Training details](#training-details)
- [Known issues](#known-issues)
- [Acknowledgements](#acknowledgements)

---

## Features

- **DiT backbone with AdaLN-Zero.** The timestep conditions every block through adaptive LayerNorm with zero-initialised gates.
- **Text conditioning through cross-attention** on frozen CLIP ViT-L/14 token embeddings, with padding masks.
- **Rectified flow matching.** The model predicts the velocity `x1 − x0` along a straight path from noise to data.
- **Logit-normal timestep sampling** (as in SD3). This puts more training on the middle of the trajectory, where fine detail forms.
- **Classifier-free guidance.** Text is dropped 10% of the time in training. Guidance is applied at sampling time.
- **Pre-encoded HDF5 dataset.** The VAE and CLIP run once, before training, so training only reads tensors from disk.
- **Training features:** bf16 autocast, `torch.compile`, gradient accumulation, warmup and cosine LR schedule, EMA weights with decay warmup, gradient clipping, a fixed validation batch, TensorBoard logging and auto-resume.
- **Sampling with Heun's second-order ODE solver.** It can show the result in the terminal (sixel via `chafa`) or a matplotlib window, and it can save the denoising process as a GIF.

---

## Project structure

| File | What it does |
|---|---|
| `dl_data.py` | Streams the `brivangl/midjourney-v6-llava` dataset from Hugging Face one Parquet shard at a time. It resizes and centre-crops each image to 256×256 JPEG and writes captions to `metadata.jsonl`. |
| `prepare_data.py` | Encodes every image with the SD VAE (to 4×32×32 latents) and every caption with CLIP (to 77×768 tokens and a mask). The results go into one HDF5 file. |
| `data.py` | `HDF5LatentDataset` for training. Run it directly to decode a few samples and check the data. |
| `model.py` | The `MicroFlowDiT` model: patch embedding, 2D sin-cos positions, timestep embedder, DiT blocks and final layer. |
| `train.py` | The training loop. |
| `generate_images.py` | Interactive prompt-to-image sampling from a checkpoint. |
| `compare_epochs.py` | Renders a grid of prompts × epoch checkpoints, all from the same starting noise. |
| `checkpoints/` | Checkpoints (`latest.pt`, `epoch_XXX.pt`) and TensorBoard logs (`logs/`). |

---

## Requirements

**Hardware**
- An **NVIDIA GPU with CUDA** is needed for training, because `train.py` uses CUDA autocast and `torch.compile`. Data preparation and generation also run on a CPU, but very slowly.
- **Disk space:** about 15–25 GB for 1M images at 256×256 JPEG, plus the latent HDF5 file. Each sample takes about 134 KB before compression (most of that is the 77×768 fp16 text tokens), so 1M samples is on the order of 100+ GB even with LZF compression. You can lower `MAX_IMAGES` / `MAX_SAMPLES` for a smaller run.

**Software**
- Python 3.10+
- PyTorch 2.1+ with CUDA
- The Python packages listed below
- Optional: [`chafa`](https://hpjansson.org/chafa/) and a terminal that supports sixel graphics, so that Linux and macOS can show images in the terminal. Windows uses a matplotlib window instead.

---

## Installation

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. Install PyTorch with the CUDA build for your driver
#    (choose the right command at https://pytorch.org/get-started/locally/)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 3. Install everything else
pip install diffusers transformers huggingface_hub h5py numpy pillow matplotlib tqdm requests pyarrow psutil tensorboard
```

Or, after step 2, run `pip install -r requirements.txt`.

**Windows only:** `torch.compile` needs Triton, which the Linux wheels already include:

```bash
pip install triton-windows
```

**Optional terminal image viewer (Linux/macOS):**

```bash
sudo apt install chafa      # Debian/Ubuntu
brew install chafa          # macOS
```

The first time you run a script, it downloads the pretrained VAE (`stabilityai/sd-vae-ft-mse`) and CLIP (`openai/clip-vit-large-patch14`) from the Hugging Face Hub and caches them.

---

## Quick start

```bash
python dl_data.py                 # 1. download and crop images to ./midjourney_data/
python prepare_data.py            # 2. encode to ./midjourney_latents.h5   (fix the path first, see Known issues)
python train.py                   # 3. train, checkpoints go to ./checkpoints/
python generate_images.py         # 4. type prompts to generate images
```

---

## Pipeline in detail

### 1. Download the dataset

```bash
python dl_data.py
```

This downloads Parquet shards of [`brivangl/midjourney-v6-llava`](https://huggingface.co/datasets/brivangl/midjourney-v6-llava) one at a time. For each image it:

- resizes the short side to 256 px and centre-crops it to 256×256
- saves it as `midjourney_data/images/000000.jpg`, `000001.jpg`, …
- adds `{"image": "...", "text": "..."}` to `midjourney_data/metadata.jsonl`
- deletes each shard once it has been processed, to save disk space

The download can be **resumed**. It counts the lines already in `metadata.jsonl` and carries on from there.

Settings are constants at the top of the file:

| Constant | Default | Meaning |
|---|---|---|
| `MAX_IMAGES` | `1000000` | Stop after this many images |
| `JPEG_QUALITY` | `90` | Quality of the saved JPEGs |
| `START_SHARD` | `0` | Skip the shards before this index |

### 2. Pre-encode images and captions to latents

```bash
python prepare_data.py
```

This runs the frozen **SD VAE** and **CLIP text encoder** over the dataset once, in fp16 autocast on the GPU, and writes `midjourney_latents.h5` with three datasets:

| Dataset | Shape | dtype |
|---|---|---|
| `latents` | `[N, 4, 32, 32]` (VAE mean × 0.18215) | float32 |
| `text_tokens` | `[N, 77, 768]` (CLIP last hidden state) | float16 |
| `attention_mask` | `[N, 77]` | uint8 |

Settings: `MAX_SAMPLES`, `BATCH_SIZE` (64), `NUM_WORKERS` (8) and `PREFETCH_FACTOR` (4). If you get out-of-memory errors, lower `BATCH_SIZE`. If you have few CPU cores, lower `NUM_WORKERS`.

### 3. (Optional) Check the encoded data

```bash
python data.py --h5_path ./midjourney_latents.h5 --jsonl_path ./midjourney_data/metadata.jsonl --samples 3
```

This decodes the first few latents back to RGB with the VAE, shows them next to their prompts, and prints the tensor shapes. Use it to confirm that encoding worked.

### 4. Train

```bash
python train.py                                   # defaults below
python train.py --batch_size 16 --epochs 20       # smaller GPU or shorter run
python train.py --resume none                     # force a fresh start
python train.py --resume ./checkpoints/epoch_010.pt
```

| Argument | Default | Meaning |
|---|---|---|
| `--h5_path` | `./midjourney_latents.h5` | The encoded dataset |
| `--save_dir` | `./checkpoints` | Where checkpoints and logs go |
| `--resume` | `auto` | `auto` resumes from `save_dir/latest.pt` if it exists. `none` starts fresh. A path resumes from that file. |
| `--batch_size` | `32` | Micro-batch size. The effective batch is this × `GRAD_ACCUM_STEPS` (8), so 256 by default. |
| `--epochs` | `40` | Total epochs. The LR schedule is based on this number. |

**Checkpoints**
- `latest.pt` is overwritten every 1,000 optimizer steps and at the end of each epoch.
- `epoch_XXX.pt` is saved at the end of each epoch.
- Each checkpoint holds the model weights, EMA weights, optimizer state, step and epoch counters, and the RNG states, so a resumed run continues exactly where it stopped. A run resumed from a mid-epoch save starts that epoch again from the beginning.

**Monitoring**

```bash
tensorboard --logdir checkpoints/logs
```

Every 500 optimizer steps it logs `Training/Loss`, `Training/Learning_Rate`, `Grad Norm` and `Validation/Fixed_Batch_Loss`. The validation loss uses the same batch, noise and timesteps every time, which makes it a smoother signal than the training loss.

Other hyperparameters (LR, warmup, EMA decay, CFG dropout, logging intervals) are constants at the top of `train.py`. The DataLoader uses `num_workers=6`, which is also set in that file.

### 5. Generate images

```bash
python generate_images.py
python generate_images.py --checkpoint ./checkpoints/epoch_030.pt --steps 50 --cfg 4.0
python generate_images.py -g          # show an animated GIF of the denoising
python generate_images.py -s          # save the denoising GIF to ./generated/
```

This opens a prompt loop. Type a prompt and press Enter to generate an image, or type `q` to quit. It samples with the **EMA weights**.

| Argument | Default | Meaning |
|---|---|---|
| `--checkpoint` | `./checkpoints/latest.pt` | Checkpoint to load |
| `--steps` | `40` | Number of Heun solver steps. Each step makes 4 model calls, except the last, which makes 2. |
| `--cfg` | `3.0` | Classifier-free guidance scale |
| `-g`, `--gif` | off | Show the denoising process as an animation |
| `-s`, `--save-gif` | off | Save the denoising GIF as `<prompt>_<timestamp>.gif` |
| `--out-dir` | `./generated` | Folder for saved GIFs |

**Display:** If `chafa` is installed (Linux/macOS), images are shown in the terminal with `chafa -f sixels` and then deleted. Press Ctrl+C to close the viewer. On Windows, or when `chafa` isn't installed, they open in a matplotlib window. With no display at all (for example over SSH), the image is saved as a PNG in `--out-dir`. `compare_epochs.py` falls back the same way and saves `epoch_comparison.png`.

### 6. Compare checkpoints across epochs

```bash
python compare_epochs.py
python compare_epochs.py --epochs 1 10 20 30 --prompts "a red car" "a cat on a sofa" --seed 7
```

This loads `checkpoints/epoch_XXX.pt` for each epoch you list and renders a **prompts × epochs grid**. Every cell starts from the same noise, so you can see how the model improved. If a checkpoint is missing, its cells are left black.

| Argument | Default |
|---|---|
| `--prompts` | six built-in prompts (car, dog, cat, bird, person, house) |
| `--epochs` | `1 5 10 15 20 25 31` |
| `--checkpoint_dir` | `./checkpoints` |
| `--steps` / `--cfg` / `--seed` | `40` / `3.0` / `1112` |

---

## Model architecture

`MicroFlowDiT` (`model.py`), about **180M parameters** with the default settings:

| Component | Details |
|---|---|
| Input | SD VAE latent, 4×32×32 |
| Patch embedding | 2×2 conv patches → 16×16 = **256 tokens** of width 768 |
| Positional encoding | Fixed 2D sine-cosine |
| Timestep embedding | Sinusoidal embedding → 2-layer MLP (SiLU) |
| Blocks | **12 ×** DiT block: self-attention → cross-attention to CLIP tokens (masked) → MLP (ratio 4, GELU-tanh) |
| Conditioning | AdaLN-Zero: the timestep embedding produces shift, scale and gate for each of the 3 sub-layers. The gates start at zero, so each block starts as an identity function. |
| Heads | 12 attention heads |
| Output | Final AdaLN layer → linear → unpatchify to a 4×32×32 velocity |

The text does **not** pass through AdaLN. It reaches the image tokens only through cross-attention.

---

## Training details

| Setting | Value |
|---|---|
| Objective | Rectified flow: `x_t = (1−t)·x0 + t·x1`, target `v = x1 − x0`, MSE loss |
| Timestep sampling | Logit-normal, `t = sigmoid(N(0,1))` |
| CFG dropout | 10% of samples get the empty-prompt CLIP embedding (not zeros) |
| Optimizer | AdamW, LR 1e-4, betas (0.9, 0.95), eps 1e-6, weight decay 0.01 on weight matrices only |
| Schedule | 2,000-step linear warmup, then cosine decay to 10% of peak |
| Batch | 32 × 8 gradient accumulation = 256 effective |
| Precision | bf16 autocast, fp32 master weights. EMA weights are stored in bf16. |
| EMA | decay 0.9999, warmed up as `min(0.9999, (step+1)/(step+2000))` |
| Gradient clipping | 1.0 |
| Seed | 42 |

**Sampling** integrates the flow ODE from `t = 0` (noise) to `t = 1` (data) with Heun's method. Classifier-free guidance is applied at both evaluations: `v = v_uncond + cfg · (v_cond − v_uncond)`.

---

## Acknowledgements

- [Scalable Diffusion Models with Transformers (DiT)](https://arxiv.org/abs/2212.09748), Peebles & Xie
- [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747), Lipman et al., and [Rectified Flow](https://arxiv.org/abs/2209.03003), Liu et al.
- [Scaling Rectified Flow Transformers (SD3)](https://arxiv.org/abs/2403.03206), Esser et al., for logit-normal timestep sampling
- [`stabilityai/sd-vae-ft-mse`](https://huggingface.co/stabilityai/sd-vae-ft-mse) and [`openai/clip-vit-large-patch14`](https://huggingface.co/openai/clip-vit-large-patch14)
- Dataset: [`brivangl/midjourney-v6-llava`](https://huggingface.co/datasets/brivangl/midjourney-v6-llava). Check the dataset's terms before you redistribute models trained on it.