# MicroFlowDiT

A small text-to-image **Diffusion Transformer (DiT)** trained from scratch with **rectified flow matching** on a single consumer GPU, then fine-tuned from 256×256 to **512×512**.

- **~180M parameters**, all training on one **RTX 5070 (12 GB)**
- **Stage 1 (pretraining):** 1M image–caption pairs at 256×256, ≈ 35.8M images seen, **~49 hours**
- **Stage 2 (resolution fine-tune):** 250k images at 512×512, ≈ 2.0M images seen, **~9.6 hours**
- Full pipeline in this repo: dataset download → pre-encoding → training → fine-tuning → sampling

It works in the latent space of the Stable Diffusion VAE and is conditioned on CLIP text embeddings.

```
prompt ──► CLIP ViT-L/14 text encoder ──► 77×768 tokens ─┐
                                                         ▼ cross-attention
noise (4×32×32 or 4×64×64) ──► MicroFlowDiT (12 blocks, ~180M params) ──► velocity
        ▲                                                │
        └──────── Heun ODE solver, t: 0 → 1 ◄────────────┘
                              │
                              ▼
                 SD VAE decoder ──► 256×256 or 512×512 RGB image
```

---

## Samples (base model, 256×256)

Each GIF shows one generation from pure noise (t = 0) to the final image (t = 1), made with the base 256 model (steps=80, cfg=5.0). The caption is the prompt.

<table>
  <tr>
    <td align="center" width="33%"><img src="assets/samples/A_sunny_street_in_the_summer_20261218_094733.gif" width="256" alt="A sunny street in the summer"><br><sub><i>A sunny street in the summer</i></sub></td>
    <td align="center" width="33%"><img src="assets/samples/A_dark_street_on_a_snowy_winter_20261218_094806.gif" width="256" alt="A dark street on a snowy winter"><br><sub><i>A dark street on a snowy winter</i></sub></td>
    <td align="center" width="33%"><img src="assets/samples/A_bright_night_street_with_christmas_lights_20261218_094854.gif" width="256" alt="A bright night street with christmas lights"><br><sub><i>A bright night street with christmas lights</i></sub></td>
  </tr>
  <tr>
    <td align="center" width="33%"><img src="assets/samples/very_plain_old_street_during_the_day_20261218_094944.gif" width="256" alt="Very plain old street during the day"><br><sub><i>Very plain old street during the day</i></sub></td>
    <td align="center" width="33%"><img src="assets/samples/A_food_market_on_a_rainy_day_20261218_095418.gif" width="256" alt="A food market on a rainy day"><br><sub><i>A food market on a rainy day</i></sub></td>
    <td align="center" width="33%"><img src="assets/samples/A_mediterranean_view_20261218_095718.gif" width="256" alt="A mediterranean view"><br><sub><i>A mediterranean view</i></sub></td>
  </tr>
  <tr>
    <td align="center" width="33%"><img src="assets/samples/mountain_peaks_on_a_sunny_day_20261218_095126.gif" width="256" alt="Mountain peaks on a sunny day"><br><sub><i>Mountain peaks on a sunny day</i></sub></td>
    <td align="center" width="33%"><img src="assets/samples/mountain_peaks_with_a_waterfall_on_a_sunny_day_20261218_095202.gif" width="256" alt="Mountain peaks with a waterfall on a sunny day"><br><sub><i>Mountain peaks with a waterfall on a sunny day</i></sub></td>
    <td align="center" width="33%"><img src="assets/samples/A_mysterious_magical_mountain_view_with_christmas__20261218_095833.gif" width="256" alt="A mysterious magical mountain view with christmas …"><br><sub><i>A mysterious magical mountain view with christmas …</i></sub></td>
  </tr>
  <tr>
    <td align="center" width="33%"><img src="assets/samples/A_floating_island_in_the_sky_20261218_095238.gif" width="256" alt="A floating island in the sky"><br><sub><i>A floating island in the sky</i></sub></td>
    <td align="center" width="33%"><img src="assets/samples/A_floating_sky_castle_on_an_island_in_the_sky_20261218_095302.gif" width="256" alt="A floating sky castle on an island in the sky"><br><sub><i>A floating sky castle on an island in the sky</i></sub></td>
    <td align="center" width="33%"><img src="assets/samples/ship_at_sea_during_a_thunderstorm_20261218_095534.gif" width="256" alt="Ship at sea during a thunderstorm"><br><sub><i>Ship at sea during a thunderstorm</i></sub></td>
  </tr>
</table>

---

## 512×512 fine-tune: results

The base model was fine-tuned from 256×256 to 512×512 (see [Stage 2](#stage-2-resolution-fine-tune-256--512)). Every pair below uses the **same prompt and the same seed (1307)**. Sampling settings: steps=&lt;steps&gt;, cfg=&lt;cfg&gt;, shift=&lt;shift&gt;.

<p align="center">
  <img src="ftvsorig/resolutionft/after/Snowy_mountain_peaks_with_magical_lights_seed1307_20261220_105704.png" width="512" alt="Snowy mountain peaks with magical lights, 512x512, fine-tuned model">
  <br><sub><i>"Snowy mountain peaks with magical lights": fine-tuned model, full 512×512 size</i></sub>
</p>

### Resolution: sharp detail instead of smeared texture

"Before" is the base model run directly at 512×512, with its positional embeddings interpolated and the timestep shift applied, but no training at that resolution. The layout is already mostly right, but the fine texture falls apart into smears and speckles, because the model has never seen what detail looks like at that scale. After fine-tuning, the same noise turns into sharp ridges, rigging, waves and street lights.

<table>
  <tr>
    <td></td>
    <td align="center" width="18%"><sub><i>Mountain peaks on a sunny day</i></sub></td>
    <td align="center" width="18%"><sub><i>Snowy mountain peaks with magical lights</i></sub></td>
    <td align="center" width="18%"><sub><i>Ship at sea during a thunderstorm</i></sub></td>
    <td align="center" width="18%"><sub><i>A bright night street with christmas lights</i></sub></td>
    <td align="center" width="18%"><sub><i>Mediterranean view on a sunny day</i></sub></td>
  </tr>
  <tr>
    <td align="center"><b>Before</b><br><sub>base model at 512</sub></td>
    <td align="center"><img src="ftvsorig/resolutionft/before/Mountain_peaks_on_a_sunny_day_seed1307_20261220_105639.png" width="170" alt="Before: Mountain peaks on a sunny day"></td>
    <td align="center"><img src="ftvsorig/resolutionft/before/Snowy_mountain_peaks_with_magical_lights_seed1307_20261220_105629.png" width="170" alt="Before: Snowy mountain peaks with magical lights"></td>
    <td align="center"><img src="ftvsorig/resolutionft/before/Ship_at_sea_during_a_thunderstorm_seed1307_20261220_105634.png" width="170" alt="Before: Ship at sea during a thunderstorm"></td>
    <td align="center"><img src="ftvsorig/resolutionft/before/A_bright_night_street_with_christmas_lights_seed1307_20261220_105650.png" width="170" alt="Before: A bright night street with christmas lights"></td>
    <td align="center"><img src="ftvsorig/resolutionft/before/Mediterranean_view_on_a_sunny_day_seed1307_20261220_105644.png" width="170" alt="Before: Mediterranean view on a sunny day"></td>
  </tr>
  <tr>
    <td align="center"><b>After</b><br><sub>512 fine-tune</sub></td>
    <td align="center"><img src="ftvsorig/resolutionft/after/Mountain_peaks_on_a_sunny_day_seed1307_20261220_105714.png" width="170" alt="After: Mountain peaks on a sunny day"></td>
    <td align="center"><img src="ftvsorig/resolutionft/after/Snowy_mountain_peaks_with_magical_lights_seed1307_20261220_105704.png" width="170" alt="After: Snowy mountain peaks with magical lights"></td>
    <td align="center"><img src="ftvsorig/resolutionft/after/Ship_at_sea_during_a_thunderstorm_seed1307_20261220_105709.png" width="170" alt="After: Ship at sea during a thunderstorm"></td>
    <td align="center"><img src="ftvsorig/resolutionft/after/A_bright_night_street_with_christmas_lights_seed1307_20261220_105724.png" width="170" alt="After: A bright night street with christmas lights"></td>
    <td align="center"><img src="ftvsorig/resolutionft/after/Mediterranean_view_on_a_sunny_day_seed1307_20261220_105719.png" width="170" alt="After: Mediterranean view on a sunny day"></td>
  </tr>
</table>

### Style control: distinct styles instead of one painterly look

An unexpected result of the fine-tune: the model became much better at **following a style in the prompt**. Below, only the style words change. Same subject, same seed.

The base model (here at its native 256×256, shown enlarged) renders oil painting, digital painting, gouache and anime almost identically, as one generic painted look. The fine-tuned model separates them clearly: visible brush strokes for oil, smooth shading for digital painting, flat poster-like colours for gouache, clean lines and soft gradients for anime, and a realistic, shallow-depth-of-field photo for "photograph".

<table>
  <tr>
    <td></td>
    <td align="center" width="18%"><b>Photograph</b></td>
    <td align="center" width="18%"><b>Oil painting</b></td>
    <td align="center" width="18%"><b>Digital painting</b></td>
    <td align="center" width="18%"><b>Gouache</b></td>
    <td align="center" width="18%"><b>Anime background</b></td>
  </tr>
  <tr>
    <td align="center"><b>Before</b><br><sub>base model, 256</sub></td>
    <td align="center"><img src="ftvsorig/betterdetail/before/a_photograph_of_a_food_market_on_a_sunny_day_sharp_seed1307_20261220_104328.png" width="170" alt="Before: Photograph"></td>
    <td align="center"><img src="ftvsorig/betterdetail/before/an_oil_painting_of_a_food_market_ona_sunny_day_seed1307_20261220_104352.png" width="170" alt="Before: Oil painting"></td>
    <td align="center"><img src="ftvsorig/betterdetail/before/a_digital_painting_of_a_food_market_on_a_sunny_day_seed1307_20261220_104429.png" width="170" alt="Before: Digital painting"></td>
    <td align="center"><img src="ftvsorig/betterdetail/before/a_gouache_illustration_of_a_food_market_on_a_sunny_seed1307_20261220_104602.png" width="170" alt="Before: Gouache"></td>
    <td align="center"><img src="ftvsorig/betterdetail/before/an_anime_background_painting_of_a_food_market_on_a_seed1307_20261220_104442.png" width="170" alt="Before: Anime background"></td>
  </tr>
  <tr>
    <td align="center"><b>After</b><br><sub>512 fine-tune</sub></td>
    <td align="center"><img src="ftvsorig/betterdetail/after/a_photograph_of_a_food_market_on_a_sunny_day_sharp_seed1307_20261220_104721.png" width="170" alt="After: Photograph"></td>
    <td align="center"><img src="ftvsorig/betterdetail/after/an_oil_painting_of_a_food_market_on_a_sunny_day_seed1307_20261220_104730.png" width="170" alt="After: Oil painting"></td>
    <td align="center"><img src="ftvsorig/betterdetail/after/a_digital_painting_of_a_food_market_on_a_sunny_day_seed1307_20261220_104738.png" width="170" alt="After: Digital painting"></td>
    <td align="center"><img src="ftvsorig/betterdetail/after/a_gouache_illustration_of_a_food_market_on_a_sunny_seed1307_20261220_104803.png" width="170" alt="After: Gouache"></td>
    <td align="center"><img src="ftvsorig/betterdetail/after/an_anime_background_painting_of_a_food_market_on_a_seed1307_20261220_104753.png" width="170" alt="After: Anime background"></td>
  </tr>
</table>

| Style | Prompt |
|---|---|
| Photograph | `a photograph of a food market on a sunny day, sharp focus, DSLR` |
| Oil painting | `an oil painting of a food market on a sunny day` |
| Digital painting | `a digital painting of a food market on a sunny day, smooth shading, soft lighting, highly detailed` |
| Gouache | `a gouache illustration of a food market on a sunny day, smooth flat colors, warm sunlight` |
| Anime background | `an anime background painting of a food market on a sunny day, clean lines, soft colors` |

**A practical takeaway:** the Midjourney training data mixes photos, digital art and paintings. With no style in the prompt, the model picks one per seed, so some images come out painterly ("blotchy") and others clean. Naming a style ("a photograph of …", "a digital painting of …") gives much more consistent results.

---

## Contents

- [512×512 fine-tune: results](#512512-fine-tune-results)
- [Stage 1: pretraining at 256×256](#stage-1-pretraining-at-256256)
- [Stage 2: resolution fine-tune (256 → 512)](#stage-2-resolution-fine-tune-256--512)
- [Roadmap](#roadmap)
- [Features](#features)
- [Project structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Pipeline in detail: pretraining](#pipeline-in-detail-pretraining)
- [Pipeline in detail: 512 fine-tune](#pipeline-in-detail-512-fine-tune)
- [Generating images](#generating-images)
- [Model architecture](#model-architecture)
- [Training details](#training-details)
- [Acknowledgements](#acknowledgements)

---

## Stage 1: pretraining at 256×256

The base model was trained from scratch on **1M image–caption pairs** (256×256) from `brivangl/midjourney-v6-llava`.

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
| **GPU** | NVIDIA RTX 5070 (12 GB VRAM) |
| **CPU** | AMD Ryzen 7 9800X3D |
| **RAM** | 32 GB DDR5-6000 |
| **Storage** | NVMe SSD |
| **OS** | Fedora Linux |
| **Software** | Python 3.11, PyTorch &lt;version&gt;, CUDA &lt;version&gt; |

</details>

---

## Stage 2: resolution fine-tune (256 → 512)

The 256 model was fine-tuned to generate 512×512 images, starting from its EMA weights.

| | |
|---|---|
| **Data** | 249,536 training images + ~500 held-out validation images, 512×512 |
| **Optimizer steps** | ≈ 15,600 (8 epochs × 1,949 steps) |
| **Batch size** | 8 × 16 gradient accumulation = **128 effective** |
| **Images seen** | ≈ 2.0M |
| **Training time** | **≈ 9.6 hours** of GPU time |
| **Throughput** | ≈ 0.45 optimizer steps/s (≈ 58 images/s) |
| **Peak VRAM** | ≈ 10.5 GB |
| **Final validation loss (EMA)** | 0.735 overall: 0.576 high noise · 0.742 mid noise · 0.887 low noise |

### What it took

1. **A resolution-flexible model.** `MicroFlowDiT(latent_size=...)` takes 32 for 256 px or 64 for 512 px. At 512 there are 32×32 = **1,024 tokens** instead of 256.
2. **Positional-embedding interpolation.** The base model only ever saw positions 0–15 on its 16×16 token grid. At 512, positions are scaled to 0, 0.5, 1.0, … 15.5, so they stay in the range it knows, just more finely spaced. At 256 the scale is 1.0, so the base model behaves exactly as before. The positional embeddings aren't stored in checkpoints, so 256 weights load straight into the 512 model.
3. **Timestep shift (as in SD3).** At higher resolution, the same noise level hides less of the image, so both training and sampling spend more time at high noise: `σ' = s·σ / (1 + (s−1)·σ)` with `s = √(1024/256) = 2`.
4. **A clean dataset.** The source dataset has 4 images per prompt. The fine-tune keeps **one per prompt**, for the most variety per gigabyte, and holds out validation images **by prompt**, so no near-duplicate of a validation image appears in training.
5. **Proper validation.** 256 held-out images, fixed noise and evenly spaced timesteps. Both the active and the EMA model are scored, split into high, mid and low noise.

### What I learned

- **Most of the improvement came early.** Validation loss dropped sharply in the first ~2k steps, then flattened. Samples from epoch 4 and epoch 8 look practically the same, so the run could have stopped at epoch 2–4.
- **No overfitting:** held-out loss decreased for the whole run.
- **Layout was already there; texture was the problem.** High-noise loss (composition) flattened first; low-noise loss (fine detail) kept improving until the end.
- **The remaining limit is model size.** Small details such as faces, hands and distant people are still rough. That's typical for a 180M model with a 4-channel SD VAE.

---

## Roadmap

The repo is organised in stages. Releases: [`v1.0-base-256`](../../tree/v1.0-base-256) (base model) and [`v1.1-512`](../../tree/v1.1-512) (512 fine-tune).

- [x] **Pretraining** at 256×256 (`pretrain/`)
- [x] **Resolution fine-tuning** 256 → 512 (`finetune/resolution_512/`)
- [ ] **Quality-tuning** on a curated, sharp subset
- [ ] **Reflow / step distillation**: same quality in far fewer sampling steps
- [ ] **Preference tuning** (Diffusion-DPO)
- [ ] Release weights on the Hugging Face Hub

---

## Features

- **DiT backbone with AdaLN-Zero.** The timestep conditions every block through adaptive LayerNorm with zero-initialised gates.
- **Text conditioning through cross-attention** on frozen CLIP ViT-L/14 token embeddings, with padding masks.
- **Rectified flow matching.** The model predicts the velocity `x1 − x0` along a straight path from noise to data.
- **Logit-normal timestep sampling** (as in SD3), plus a **resolution-dependent timestep shift** for 512 px.
- **Classifier-free guidance.** Text is dropped 10% of the time in training. Guidance is applied at sampling time.
- **Resolution-flexible model** with interpolated sin-cos positional embeddings: one set of model code for 256 or 512 px.
- **Pre-encoded HDF5 datasets.** The VAE and CLIP run once, before training, so training only reads tensors from disk.
- **Training features:** bf16 autocast, `torch.compile`, gradient accumulation, warmup and cosine LR schedule, EMA weights with decay warmup, gradient clipping, fixed validation sets, TensorBoard logging and auto-resume.
- **Resumable data pipeline for the fine-tune:** the downloader and encoder can be stopped and restarted at any point without duplicating or losing data.
- **Sampling with Heun's second-order ODE solver.** Seeded, reproducible generation. It can show results in the terminal and save the final image (PNG) or the whole denoising process (GIF).

---

## Project structure

```
MicroFlowDiT/
├── microflowdit/                 # shared library code, imported by every stage
│   ├── model.py                  # the MicroFlowDiT model (256 or 512 px)
│   └── data.py                   # HDF5LatentDataset (+ a data sanity-check viewer)
├── pretrain/                     # stage 1: pretraining at 256×256
│   ├── dl_data.py                # download + crop the dataset
│   ├── prepare_data.py           # encode images (VAE) and captions (CLIP) to HDF5
│   └── train.py                  # training loop
├── finetune/
│   └── resolution_512/           # stage 2: fine-tune to 512×512
│       ├── dl_data_512_finetune.py
│       ├── prepare_data_512_finetune.py
│       └── train_512_finetune.py
├── scripts/
│   ├── generate_images.py        # interactive prompt → image sampling
│   └── compare_epochs.py         # prompts × checkpoints comparison grid
├── assets/samples/               # base-model GIFs shown in this README
├── ftvsorig/                     # before/after comparisons for the 512 fine-tune
│   ├── resolutionft/             #   resolution: base at 512 vs fine-tuned
│   └── betterdetail/             #   style control: base vs fine-tuned
├── data/                         # datasets and HDF5 latents (not committed)
├── checkpoints/                  # weights and TensorBoard logs (not committed)
└── requirements.txt
```

All commands are run **from the repo root** with `python -m`, so that `microflowdit` can be imported from any stage folder.

| File | What it does |
|---|---|
| `pretrain/dl_data.py` | Streams `brivangl/midjourney-v6-llava` from Hugging Face one Parquet shard at a time, resizes and centre-crops each image to 256×256 JPEG, and writes captions to `metadata.jsonl`. |
| `pretrain/prepare_data.py` | Encodes every image with the SD VAE (to 4×32×32 latents) and every caption with CLIP (to 77×768 tokens and a mask) into one HDF5 file. |
| `pretrain/train.py` | The pretraining loop. |
| `finetune/resolution_512/dl_data_512_finetune.py` | Downloads the 512 dataset: one image per prompt, 512×512 centre crops, held-out validation prompts. Resumable. |
| `finetune/resolution_512/prepare_data_512_finetune.py` | Encodes the 512 training and validation sets to HDF5 (4×64×64 latents). Resumable. |
| `finetune/resolution_512/train_512_finetune.py` | The fine-tuning loop: starts from the 256 EMA weights, with timestep shift and held-out validation. |
| `microflowdit/model.py` | Patch embedding, 2D sin-cos positions, timestep embedder, DiT blocks and final layer. |
| `microflowdit/data.py` | `HDF5LatentDataset` for training. Run it directly to decode a few samples and check the data. |
| `scripts/generate_images.py` | Interactive prompt-to-image sampling from a checkpoint, at 256 or 512. |
| `scripts/compare_epochs.py` | Renders a grid of prompts × epoch checkpoints (256 model), all from the same starting noise. |

---

## Requirements

**Hardware**
- An **NVIDIA GPU with CUDA** is needed for training, because the training scripts use CUDA autocast and `torch.compile`. Data preparation and generation also run on a CPU, but very slowly.
- **Disk space, pretraining (1M images at 256):**
  - about 15–25 GB for the 256×256 JPEGs
  - 100+ GB for the latent HDF5 file. Each sample is about 134 KB before compression, mostly the 77×768 fp16 text tokens.
  - Lower `MAX_IMAGES` / `MAX_SAMPLES` for a smaller run.
- **Disk space, 512 fine-tune (250k images):** about 25–40 GB for the 512×512 JPEGs plus about 35–40 GB for the HDF5 files.

**Software**
- Python 3.10+
- PyTorch 2.1+ with CUDA (RTX 50-series GPUs need a CUDA 12.8+ build)
- The packages in `requirements.txt`
- Optional: [`chafa`](https://hpjansson.org/chafa/) to show images in the terminal on Linux/macOS. Windows uses a matplotlib window instead.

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
pip install -r requirements.txt
```

**Windows only:** `torch.compile` needs Triton, which the Linux wheels already include:

```bash
pip install triton-windows
```

**Optional terminal image viewer (Linux/macOS):**

```bash
sudo dnf install chafa      # Fedora
sudo apt install chafa      # Debian/Ubuntu
brew install chafa          # macOS
```

The first time you run a script, it downloads the pretrained VAE (`stabilityai/sd-vae-ft-mse`) and CLIP (`openai/clip-vit-large-patch14`) from the Hugging Face Hub and caches them.

---

## Quick start

**Stage 1: pretrain at 256**
```bash
python -m pretrain.dl_data              # 1. download and crop images to ./data/midjourney_data/
python -m pretrain.prepare_data         # 2. encode to ./data/midjourney_latents.h5
python -m pretrain.train                # 3. train, checkpoints go to ./checkpoints/
```

**Stage 2: fine-tune to 512**
```bash
python -m finetune.resolution_512.dl_data_512_finetune       # 4. download 512 images to ./data/midjourney_512/
python -m finetune.resolution_512.prepare_data_512_finetune  # 5. encode to ./data/midjourney_512_*latents.h5
python -m finetune.resolution_512.train_512_finetune         # 6. fine-tune, checkpoints go to ./checkpoints/ft512/
```

**Generate**
```bash
python -m scripts.generate_images -d                                                   # 256 model
python -m scripts.generate_images --res 512 --checkpoint checkpoints/ft512/latest.pt -d # 512 model
```

---

## Pipeline in detail: pretraining

### 1. Download the dataset

```bash
python -m pretrain.dl_data
```

This downloads Parquet shards of [`brivangl/midjourney-v6-llava`](https://huggingface.co/datasets/brivangl/midjourney-v6-llava) one at a time. For each image it:

- resizes the short side to 256 px and centre-crops it to 256×256
- saves it as `data/midjourney_data/images/000000.jpg`, `000001.jpg`, …
- adds `{"image": "...", "text": "..."}` to `data/midjourney_data/metadata.jsonl`, using the dataset's short `prompt` captions
- deletes each shard once it has been processed, to save disk space

**Resuming:** the script counts the lines already in `metadata.jsonl`, but it starts again from `START_SHARD`. A restarted run therefore processes the first shards a second time. Set `START_SHARD` past the shards you've already finished before restarting. (The 512 downloader handles resuming properly.)

Settings are constants at the top of the file:

| Constant | Default | Meaning |
|---|---|---|
| `MAX_IMAGES` | `1000000` | Stop after this many images |
| `JPEG_QUALITY` | `90` | Quality of the saved JPEGs |
| `START_SHARD` | `0` | Skip the shards before this index |

### 2. Pre-encode images and captions to latents

```bash
python -m pretrain.prepare_data
```

This runs the frozen **SD VAE** and **CLIP text encoder** over the dataset once, in fp16 autocast on the GPU, and writes `data/midjourney_latents.h5` with three datasets:

| Dataset | Shape | dtype |
|---|---|---|
| `latents` | `[N, 4, 32, 32]` (VAE mean × 0.18215) | float32 |
| `text_tokens` | `[N, 77, 768]` (CLIP last hidden state) | float16 |
| `attention_mask` | `[N, 77]` | uint8 |

Settings: `MAX_SAMPLES`, `BATCH_SIZE` (64), `NUM_WORKERS` (8) and `PREFETCH_FACTOR` (4). If you get out-of-memory errors, lower `BATCH_SIZE`. If you have few CPU cores, lower `NUM_WORKERS`.

### 3. (Optional) Check the encoded data

```bash
python -m microflowdit.data --samples 3
```

This decodes the first few latents back to RGB with the VAE, shows them next to their prompts, and prints the tensor shapes. Use it to confirm that encoding worked. `--h5_path` and `--jsonl_path` default to the files in `data/`.

### 4. Train

```bash
python -m pretrain.train                                   # defaults below
python -m pretrain.train --batch_size 16 --epochs 20       # smaller GPU or shorter run
python -m pretrain.train --resume none                     # force a fresh start
python -m pretrain.train --resume ./checkpoints/epoch_010.pt
```

| Argument | Default | Meaning |
|---|---|---|
| `--h5_path` | `./data/midjourney_latents.h5` | The encoded dataset |
| `--save_dir` | `./checkpoints` | Where checkpoints and logs go |
| `--resume` | `auto` | `auto` resumes from `save_dir/latest.pt` if it exists. `none` starts fresh. A path resumes from that file. |
| `--batch_size` | `32` | Micro-batch size. The effective batch is this × `GRAD_ACCUM_STEPS` (8), so 256 by default. The sample run used `--batch_size 16` (128 effective). |
| `--epochs` | `40` | Total epochs. The LR schedule is based on this number. |

**Checkpoints**
- `latest.pt` is overwritten every 1,000 optimizer steps and at the end of each epoch.
- `epoch_XXX.pt` is saved at the end of each epoch.
- Each checkpoint holds the model weights, EMA weights, optimizer state, step and epoch counters, and the RNG states, so a resumed run continues exactly where it stopped. A run resumed from a mid-epoch save starts that epoch again from the beginning.

**Monitoring**

```bash
tensorboard --logdir checkpoints/logs
```

Every 500 optimizer steps it logs `Training/Loss`, `Training/Learning_Rate`, `Grad Norm` and `Validation/Fixed_Batch_Loss`. The validation loss uses the same batch, noise and timesteps every time, which makes it a smoother signal than the training loss. (In pretraining, that batch comes from the training data. The fine-tune uses held-out images instead.)

Other hyperparameters (LR, warmup, EMA decay, CFG dropout, logging intervals) are constants at the top of `pretrain/train.py`. The DataLoader uses `num_workers=6`, which is also set in that file.

---

## Pipeline in detail: 512 fine-tune

### 1. Download the 512 dataset

```bash
python -m finetune.resolution_512.dl_data_512_finetune
```

- Keeps **one image per prompt**: the dataset stores 4 images per prompt in a row, so it takes the first image of each block.
- Resizes the short side to 512 and centre-crops to 512×512, skipping images smaller than 512 instead of upscaling them.
- Holds out about 1 in 500 prompts for validation (`val_metadata.jsonl`). The choice is based on the prompt text, so every image with a held-out prompt stays out of training.
- Downloads with `huggingface_hub` (parallel chunks) and can be **stopped and restarted at any point**: `progress.json` records the shard and position, and shards that are already finished are skipped without being downloaded again.

Output: `data/midjourney_512/images/`, `metadata.jsonl`, `val_metadata.jsonl`. The whole dataset has to be scanned to pick one image per prompt, so expect several hours.

### 2. Encode to HDF5

```bash
python -m finetune.resolution_512.prepare_data_512_finetune
```

Writes `data/midjourney_512_latents.h5` (training) and `data/midjourney_512_val_latents.h5` (validation), with the same three datasets as pretraining. Latents are `[N, 4, 64, 64]` and stored in float16. It uses one sample per HDF5 chunk for fast random reads, skips broken images, and **can resume** after an interruption. The VAE needs much more memory at 512, so lower `BATCH_SIZE` (the sample run used 8) if you run out of memory.

### 3. Fine-tune

```bash
python -m finetune.resolution_512.train_512_finetune
python -m finetune.resolution_512.train_512_finetune --batch_size 4 --grad_accum 32   # if out of memory
```

| Argument | Default | Meaning |
|---|---|---|
| `--init` | `./checkpoints/latest.pt` | 256 checkpoint to start from (its EMA weights are used) |
| `--h5_path` / `--val_h5_path` | `./data/midjourney_512_latents.h5` / `..._val_latents.h5` | Training and validation data |
| `--save_dir` | `./checkpoints/ft512` | Where fine-tune checkpoints and logs go. The 256 checkpoints are never touched. |
| `--batch_size` / `--grad_accum` | `8` / `16` | Micro-batch × accumulation = 128 effective |
| `--epochs` | `8` | Total epochs (≈ 1,949 optimizer steps each) |
| `--no_resume` | off | Ignore `save_dir/latest.pt` and start again from `--init` |
| `--no_compile` | off | Skip `torch.compile` |

**Monitoring:** `tensorboard --logdir checkpoints/ft512/logs`. Every 250 optimizer steps it logs the training loss, learning rate and gradient norm, plus `Validation_model/*` and `Validation_ema/*`: held-out loss overall and for high, mid and low noise. Step 0 is logged before training, so every curve starts from the "before" value.

---

## Generating images

```bash
python -m scripts.generate_images -d                                   # 256 model, show the image
python -m scripts.generate_images --res 512 --checkpoint checkpoints/ft512/latest.pt -d -sd
python -m scripts.generate_images --res 512 --checkpoint checkpoints/ft512/latest.pt --seed 1307 -sg
```

This opens a prompt loop. Type a prompt and press Enter to generate an image, or type `q` to quit. It samples with the **EMA weights**. Each generation prints its seed, so any image can be reproduced.

| Argument | Default | Meaning |
|---|---|---|
| `--checkpoint` | `./checkpoints/latest.pt` | Checkpoint to load |
| `--res` | `256` | `256` for the base model, `512` for the fine-tuned model |
| `--steps` | `80` | Number of Heun solver steps. Each step makes 4 model calls, except the last, which makes 2. |
| `--cfg` | `5.0` | Classifier-free guidance scale. 3–4 often gives cleaner textures at 512. |
| `--shift` | `1.0` at 256, `2.0` at 512 | Timestep shift |
| `--seed` | random | Fixed seed for reproducible images |
| `-d`, `--display` | off | Show the final image in the terminal |
| `-g`, `--gif` | off | Show the denoising process as an animation |
| `-sd`, `--save-image` | off | Save the final image as `<prompt>_seed<seed>_<timestamp>.png` |
| `-sg`, `--save-gif` | off | Save the denoising GIF as `<prompt>_seed<seed>_<timestamp>.gif` |
| `--out-dir` | `./my_gifs` | Folder for saved images and GIFs |

**Display:** on Linux/macOS, images are shown in the terminal with `chafa` using the kitty graphics protocol, which works in the kitty terminal. For other terminals, change the `-f kitty` format in `display_and_delete`, or remove it so chafa picks a format itself. Press Ctrl+C to close the viewer. On Windows, images open in a matplotlib window.

### Compare checkpoints across epochs

```bash
python -m scripts.compare_epochs
python -m scripts.compare_epochs --epochs 1 10 20 30 --prompts "a red car" "a cat on a sofa" --seed 7
```

This loads `checkpoints/epoch_XXX.pt` for each epoch you list and renders a **prompts × epochs grid**. Every cell starts from the same noise, so you can see how the model improved. If a checkpoint is missing, its cells are left black. This script currently supports the 256 model only.

| Argument | Default |
|---|---|
| `--prompts` | six built-in prompts (car, dog, cat, bird, person, house) |
| `--epochs` | `1 5 10 15 20 25 31` |
| `--checkpoint_dir` | `./checkpoints` |
| `--steps` / `--cfg` / `--seed` | `40` / `3.0` / `1112` |

---

## Model architecture

`MicroFlowDiT` (`microflowdit/model.py`), about **180M parameters** with the default settings:

| Component | Details |
|---|---|
| Input | SD VAE latent, 4×32×32 (256 px) or 4×64×64 (512 px) |
| Patch embedding | 2×2 conv patches → 16×16 = **256 tokens** (or 32×32 = **1,024 tokens** at 512) of width 768 |
| Positional encoding | Fixed 2D sine-cosine, scaled to the 16×16 pretraining grid at any resolution |
| Timestep embedding | Sinusoidal embedding → 2-layer MLP (SiLU) |
| Blocks | **12 ×** DiT block: self-attention → cross-attention to CLIP tokens (masked) → MLP (ratio 4, GELU-tanh) |
| Conditioning | AdaLN-Zero: the timestep embedding produces shift, scale and gate for each of the 3 sub-layers. The gates start at zero, so each block starts as an identity function. |
| Heads | 12 attention heads |
| Output | Final AdaLN layer → linear → unpatchify to a velocity of the same shape as the input |

The text does **not** pass through AdaLN. It reaches the image tokens only through cross-attention.

---

## Training details

| Setting | Pretraining (256) | Fine-tune (512) |
|---|---|---|
| Objective | Rectified flow: `x_t = (1−t)·x0 + t·x1`, target `v = x1 − x0`, MSE loss | same |
| Timestep sampling | Logit-normal, `t = sigmoid(N(0,1))` | Logit-normal + timestep shift 2.0 |
| CFG dropout | 10% of samples get the empty-prompt CLIP embedding (not zeros) | same |
| Initialisation | random | EMA weights of the 256 model |
| Optimizer | AdamW, LR 1e-4, betas (0.9, 0.95), eps 1e-6, weight decay 0.01 on weight matrices only | same, LR **5e-5**, fresh optimizer state |
| Schedule | 2,000-step linear warmup, then cosine decay to 10% of peak | **500**-step warmup, then cosine decay to 10% |
| Batch | Code default 32 × 8 = 256 effective (the sample run used 16 × 8 = 128) | 8 × 16 = 128 effective |
| Precision | bf16 autocast, fp32 master weights, fp32 EMA | same |
| EMA | decay 0.9999, warmed up as `min(0.9999, (step+1)/(step+2000))` | decay **0.9995**, 500-step warmup |
| Validation | fixed batch from the training data | 256 held-out images, active + EMA model, split by noise level |
| Gradient clipping | 1.0 | 1.0 |
| Seed | 42 | 42 |

The fine-tune EMA decay is lower because 0.9999 averages over ~10k steps, about as long as the whole fine-tune; the EMA would still have looked mostly like the 256 model. The EMA is kept in fp32 on purpose: each update moves it by only 0.05% of the gap to the model, which is smaller than bf16 can represent.

**Sampling** integrates the flow ODE from `t = 0` (noise) to `t = 1` (data) with Heun's method, using shifted timesteps at 512. Classifier-free guidance is applied at both evaluations: `v = v_uncond + cfg · (v_cond − v_uncond)`.

---

## Acknowledgements

- [Scalable Diffusion Models with Transformers (DiT)](https://arxiv.org/abs/2212.09748), Peebles & Xie
- [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747), Lipman et al., and [Rectified Flow](https://arxiv.org/abs/2209.03003), Liu et al.
- [Scaling Rectified Flow Transformers (SD3)](https://arxiv.org/abs/2403.03206), Esser et al., for logit-normal timestep sampling and the resolution-dependent timestep shift
- [PixArt-α](https://arxiv.org/abs/2310.00426), Chen et al., for positional-embedding interpolation when changing resolution
- [`stabilityai/sd-vae-ft-mse`](https://huggingface.co/stabilityai/sd-vae-ft-mse) and [`openai/clip-vit-large-patch14`](https://huggingface.co/openai/clip-vit-large-patch14)
- Dataset: [`brivangl/midjourney-v6-llava`](https://huggingface.co/datasets/brivangl/midjourney-v6-llava). Check the dataset's terms before you redistribute models trained on it.