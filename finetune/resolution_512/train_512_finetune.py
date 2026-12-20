"""Fine-tune MicroFlowDiT from 256px to 512px.

Same training loop as pretrain/train.py, with these changes:
  - the model is built for 512px (64x64 latents, 1024 tokens)
  - the first run starts from the EMA weights of your 256 checkpoint (--init)
  - a fresh optimizer, lower LR, short warmup, faster EMA
  - timestep shift during training (more steps at high noise, like SD3 at higher resolutions)
  - validation on held-out images, for both the active and the EMA model,
    split into high / mid / low noise so you can see where it improves

Run from the repo root:
    python -m finetune.resolution_512.train_512_finetune
    python -m finetune.resolution_512.train_512_finetune --batch_size 4 --grad_accum 32   # if OOM
"""

import argparse
import math
import os

import h5py
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import CLIPTextModel, CLIPTokenizer
from torch.utils.tensorboard import SummaryWriter

from microflowdit.data import HDF5LatentDataset
from microflowdit.model import MicroFlowDiT

# ============================================================
# Hyperparameters (changes from pretraining marked with  <-)
# ============================================================
SEED = 42
LATENT_SIZE = 64            # <- 512px images

LR = 5e-5                   # <- half of pretraining
WEIGHT_DECAY = 1e-2
BETAS = (0.9, 0.95)
ADAM_EPS = 1e-6
GRAD_CLIP_NORM = 1.0

EMA_DECAY = 0.9995         
EMA_WARMUP_STEPS = 500      

CFG_DROPOUT = 0.10

WARMUP_STEPS = 500         
MIN_LR_RATIO = 0.1

TIMESTEP_SHIFT = 2.0        # <- sqrt(1024 tokens / 256 tokens). Must match --shift in generate_images.py

VAL_SAMPLES = 256      
LOG_EVERY = 250
CHECKPOINT_EVERY = 1000


def build_param_groups(model, weight_decay):
    """Excludes biases, norms, and other 1D params from weight decay."""
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "norm" in name.lower() or "bias" in name.lower():
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def update_ema(ema_model, model, step, base_decay, warmup_steps):
    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    decay = min(base_decay, (step + 1) / (step + warmup_steps))
    with torch.no_grad():
        for ema_param, model_param in zip(ema_model.parameters(), raw_model.parameters()):
            ema_param.mul_(decay).add_(model_param.detach(), alpha=1.0 - decay)


def save_checkpoint(path, epoch, global_step, model, ema_model, optimizer, loss):
    """epoch = last fully completed epoch index (same convention as pretrain/train.py)."""
    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    torch.save({
        "epoch": epoch,
        "global_step": global_step,
        "model_state_dict": raw_model.state_dict(),
        "ema_state_dict": ema_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": loss,
        "latent_size": LATENT_SIZE,
        "timestep_shift": TIMESTEP_SHIFT,
        "rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }, path)


def get_lr_multiplier(step, total_steps):
    if step < WARMUP_STEPS:
        return (step + 1) / max(1, WARMUP_STEPS)
    progress = (step - WARMUP_STEPS) / max(1, total_steps - WARMUP_STEPS)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return MIN_LR_RATIO + (1.0 - MIN_LR_RATIO) * cosine


def shift_t(t, shift):
    """SD3-style timestep shift (t=0 noise, t=1 data). Same function as in generate_images.py."""
    sigma = 1.0 - t
    sigma = shift * sigma / (1.0 + (shift - 1.0) * sigma)
    return 1.0 - sigma


def sample_timesteps(b, device):
    """Logit-normal like pretraining, then shifted toward high noise for 512px."""
    return shift_t(torch.sigmoid(torch.randn(b, device=device)), TIMESTEP_SHIFT)


def compute_flow_matching_loss(model, x1, text_tokens, attention_mask, uncond_tokens, uncond_mask, device):
    b = x1.shape[0]
    x0 = torch.randn_like(x1)
    t = sample_timesteps(b, device)
    t_expand = t[:, None, None, None]
    xt = (1.0 - t_expand) * x0 + t_expand * x1
    target_v = x1 - x0

    drop = torch.rand(b, device=device) < CFG_DROPOUT
    if drop.any():
        text_tokens = text_tokens.clone()
        attention_mask = attention_mask.clone()
        text_tokens[drop] = uncond_tokens.expand(b, -1, -1)[drop]
        attention_mask[drop] = uncond_mask.expand(b, -1)[drop]

    predicted_v = model(xt, t, text_tokens, attention_mask)
    return F.mse_loss(predicted_v, target_v)


# ============================================================
# Validation on held-out images
# ============================================================
def load_val_set(val_h5_path, device):
    """Fixed validation set: the first VAL_SAMPLES held-out images, with fixed noise and
    evenly spaced timesteps, so the only thing that changes between evaluations is the model."""
    with h5py.File(val_h5_path, "r") as f:
        n = min(VAL_SAMPLES, len(f["latents"]))
        latents = torch.from_numpy(f["latents"][:n]).float()
        text = torch.from_numpy(f["text_tokens"][:n]).to(torch.bfloat16)
        mask = torch.from_numpy(f["attention_mask"][:n]).float()

    gen = torch.Generator().manual_seed(1234)
    noise = torch.randn(latents.shape, generator=gen)
    t = (torch.arange(n) + 0.5) / n                        
    t = t[torch.randperm(n, generator=gen)]                  # mixed, so every chunk has all noise levels
    print(f"Validation set: {n} held-out images from {val_h5_path}")
    return [x.to(device) for x in (latents, text, mask, noise, t)]


@torch.no_grad()
def evaluate(model, val_set, chunk_size):
    """Returns overall val loss plus the loss in three noise ranges."""
    latents, text, mask, noise, t = val_set
    per_sample = []
    was_training = model.training
    model.eval()
    for i in range(0, len(latents), chunk_size):
        x1, x0, tt = latents[i:i + chunk_size], noise[i:i + chunk_size], t[i:i + chunk_size]
        t_expand = tt[:, None, None, None]
        xt = (1.0 - t_expand) * x0 + t_expand * x1
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            pred = model(xt, tt, text[i:i + chunk_size], mask[i:i + chunk_size])
        per_sample.append(F.mse_loss(pred.float(), x1 - x0, reduction="none").mean(dim=(1, 2, 3)))
    if was_training:
        model.train()

    per_sample = torch.cat(per_sample)
    return {
        "all": per_sample.mean().item(),
        "high_noise": per_sample[t < 1 / 3].mean().item(),    # layout / composition
        "mid_noise": per_sample[(t >= 1 / 3) & (t < 2 / 3)].mean().item(),
        "low_noise": per_sample[t >= 2 / 3].mean().item(),    # fine detail / texture
    }


def log_validation(writer, model, ema_model, val_set, chunk_size, step):
    results = {}
    for name, m in (("model", model), ("ema", ema_model)):
        losses = evaluate(m, val_set, chunk_size)
        for key, value in losses.items():
            writer.add_scalar(f"Validation_{name}/{key}", value, step)
        results[name] = losses["all"]
    return results


# ============================================================
# Training
# ============================================================
def train(args):
    torch.manual_seed(SEED)
    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}")

    dataset = HDF5LatentDataset(args.h5_path)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=6,
        pin_memory=True,
        persistent_workers=True,
        drop_last=True,
    )

    # 1. Build both models at 512px
    model = MicroFlowDiT(latent_size=LATENT_SIZE).to(device)
    ema_model = MicroFlowDiT(latent_size=LATENT_SIZE).to(device)
    for param in ema_model.parameters():
        param.requires_grad = False

    optimizer = torch.optim.AdamW(build_param_groups(model, WEIGHT_DECAY), lr=LR, betas=BETAS, eps=ADAM_EPS)

    steps_per_epoch = len(dataloader) // args.grad_accum
    total_steps = args.epochs * steps_per_epoch
    start_epoch = 0
    global_step = 0
    print(f"{len(dataset):,} images | effective batch {args.batch_size * args.grad_accum} | "
          f"{steps_per_epoch:,} optimizer steps per epoch | {total_steps:,} total")

    # 2. Resume a fine-tune in progress, or start one from the 256 checkpoint
    latest_path = os.path.join(args.save_dir, "latest.pt")
    if args.resume and os.path.isfile(latest_path):
        print(f"Resuming fine-tune from '{latest_path}'...")
        checkpoint = torch.load(latest_path, map_location=device, weights_only=False)
        model.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in checkpoint["model_state_dict"].items()})
        ema_model.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in checkpoint["ema_state_dict"].items()})
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        global_step = checkpoint["global_step"]
        torch.set_rng_state(checkpoint["rng_state"].cpu())
        if checkpoint.get("cuda_rng_state") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in checkpoint["cuda_rng_state"]])
        print(f"Resuming at epoch {start_epoch + 1} (optimizer step {global_step})")
    else:
        print(f"Starting fine-tune from the EMA weights of '{args.init}'...")
        checkpoint = torch.load(args.init, map_location=device, weights_only=False)
        ema_256 = {k.replace("_orig_mod.", ""): v for k, v in checkpoint["ema_state_dict"].items()}
        # pos_embed isn't saved in checkpoints, so the 256 weights load straight into the 512 model.
        model.load_state_dict({k: v.float() for k, v in ema_256.items()})
        ema_model.load_state_dict({k: v.float() for k, v in ema_256.items()})
    # BOTH MODELS MUST STAY IN F32 (I THINK?...)
    del checkpoint

    # 3. Compile after loading weights
    if args.compile:
        model = torch.compile(model)

    # 4. Unconditional CLIP tokens for CFG dropout
    print("Pre-computing unconditional CLIP tokens and mask for CFG...")
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
    text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-large-patch14").to(device).eval()
    with torch.no_grad():
        empty_input = tokenizer([""], padding="max_length", max_length=77, return_tensors="pt")
        uncond_mask = empty_input["attention_mask"].to(device).float()
        uncond_tokens = text_encoder(
            input_ids=empty_input["input_ids"].to(device), attention_mask=uncond_mask,
        ).last_hidden_state.to(device=device, dtype=torch.bfloat16)
    del tokenizer, text_encoder
    torch.cuda.empty_cache()

    writer = SummaryWriter(log_dir=os.path.join(args.save_dir, "logs"))

    # 5. Held-out validation set. Evaluate once before training: that's the "before" baseline.
    val_set = load_val_set(args.val_h5_path, device)
    if global_step == 0:
        res = log_validation(writer, model, ema_model, val_set, args.batch_size, 0)
        print(f"Before fine-tuning: val loss {res['model']:.4f}")

    # Training loop
    for epoch in range(start_epoch, args.epochs):
        model.train()
        epoch_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        micro_step = 0

        progress = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{args.epochs}")
        for latents, text_tokens, masks in progress:
            latents = latents.to(device, non_blocking=True)
            text_tokens = text_tokens.to(device=device, dtype=torch.bfloat16, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = compute_flow_matching_loss(model, latents, text_tokens, masks, uncond_tokens, uncond_mask, device)

            if not torch.isfinite(loss):
                print(f"Non-finite loss at optimizer step {global_step}, skipping accumulation window.")
                optimizer.zero_grad(set_to_none=True)
                micro_step = 0
                accum_loss = 0.0
                continue

            (loss / args.grad_accum).backward()
            accum_loss += loss.item()
            micro_step += 1
            if micro_step < args.grad_accum:
                continue

            # Optimizer step
            lr_mult = get_lr_multiplier(global_step, total_steps)
            for group in optimizer.param_groups:
                group["lr"] = LR * lr_mult

            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            update_ema(ema_model, model, global_step, EMA_DECAY, EMA_WARMUP_STEPS)

            avg_micro_loss = accum_loss / args.grad_accum
            epoch_loss += avg_micro_loss
            global_step += 1
            micro_step = 0
            accum_loss = 0.0

            if global_step % LOG_EVERY == 0:
                writer.add_scalar("Training/Loss", avg_micro_loss, global_step)
                writer.add_scalar("Training/Learning_Rate", optimizer.param_groups[0]["lr"], global_step)
                writer.add_scalar("Grad Norm", grad_norm.item(), global_step)
                res = log_validation(writer, model, ema_model, val_set, args.batch_size, global_step)
                progress.write(f"step {global_step}: train {avg_micro_loss:.4f} | "
                               f"val {res['model']:.4f} | val (EMA) {res['ema']:.4f}")

            if global_step % CHECKPOINT_EVERY == 0:
                save_checkpoint(latest_path, epoch - 1, global_step, model, ema_model, optimizer, avg_micro_loss)

            progress.set_postfix({"loss": f"{avg_micro_loss:.4f}", "lr": f"{optimizer.param_groups[0]['lr']:.2e}"})

        avg_loss = epoch_loss / max(1, steps_per_epoch)
        print(f"Epoch {epoch + 1} Complete | Average Loss: {avg_loss:.4f}")
        save_checkpoint(latest_path, epoch, global_step, model, ema_model, optimizer, avg_loss)
        ckpt_path = os.path.join(args.save_dir, f"epoch_{epoch + 1:03d}.pt")
        save_checkpoint(ckpt_path, epoch, global_step, model, ema_model, optimizer, avg_loss)
        print(f"Saved checkpoint: {ckpt_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune MicroFlowDiT to 512px")
    parser.add_argument("--init", type=str, default="./checkpoints/latest.pt",
                        help="256px checkpoint to start from (its EMA weights are used)")
    parser.add_argument("--h5_path", type=str, default="./data/midjourney_512_latents.h5")
    parser.add_argument("--val_h5_path", type=str, default="./data/midjourney_512_val_latents.h5")
    parser.add_argument("--save_dir", type=str, default="./checkpoints/ft512")
    parser.add_argument("--no_resume", dest="resume", action="store_false",
                        help="Ignore save_dir/latest.pt and start again from --init")
    parser.add_argument("--batch_size", type=int, default=8, help="Micro-batch size")
    parser.add_argument("--grad_accum", type=int, default=16, help="Effective batch = batch_size * grad_accum")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--no_compile", dest="compile", action="store_false", help="Skip torch.compile")
    train(parser.parse_args())