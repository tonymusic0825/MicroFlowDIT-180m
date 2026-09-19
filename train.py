import argparse
import math
import os

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import CLIPTextModel, CLIPTokenizer
from torch.utils.tensorboard import SummaryWriter

from data import HDF5LatentDataset
from model import MicroFlowDiT

# ============================================================
# Hyperparameters
# ============================================================
SEED = 42

LR = 1e-4
WEIGHT_DECAY = 1e-2        # Applied only to matrix (ndim>=2) params, see build_param_groups
BETAS = (0.9, 0.95) 
ADAM_EPS = 1e-6

GRAD_ACCUM_STEPS = 8       # Effective batch = --batch_size * GRAD_ACCUM_STEPS 
GRAD_CLIP_NORM = 1.0

EMA_DECAY = 0.9999         
EMA_WARMUP_STEPS = 2000 

CFG_DROPOUT = 0.10

WARMUP_STEPS = 2000        # post-accumulation
MIN_LR_RATIO = 0.1

LOG_EVERY = 500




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
    """Updates GPU-based FP32->BF16 EMA weights directly on-device, with decay warmup."""
    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    decay = min(base_decay, (step + 1) / (step + warmup_steps))
    with torch.no_grad():
        for ema_param, model_param in zip(ema_model.parameters(), raw_model.parameters()):
            ema_param.mul_(decay).add_(
                model_param.detach(), alpha=1.0 - decay
            )


def get_lr_multiplier(step, total_steps):
    if step < WARMUP_STEPS:
        return (step + 1) / max(1, WARMUP_STEPS)
 
    progress = (step - WARMUP_STEPS) / max(1, total_steps - WARMUP_STEPS)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
 
    return MIN_LR_RATIO + (1.0 - MIN_LR_RATIO) * cosine


def compute_flow_matching_loss(
    model, x1, text_tokens, attention_mask, uncond_tokens, uncond_mask, device
):
    b = x1.shape[0]
    x0 = torch.randn_like(x1)
    t = torch.rand(b, device=device)
    t_expand = t[:, None, None, None]
    xt = (1.0 - t_expand) * x0 + t_expand * x1
    target_v = x1 - x0
 
    drop = torch.rand(b, device=device) < CFG_DROPOUT
 
    if drop.any():
        text_tokens = text_tokens.clone()
        attention_mask = attention_mask.clone()
 
        # Both text_tokens and uncond_tokens are BF16 on GPU
        text_tokens[drop] = uncond_tokens.expand(b, -1, -1)[drop]
        attention_mask[drop] = uncond_mask.expand(b, -1)[drop]
 
    predicted_v = model(xt, t, text_tokens, attention_mask)
    return F.mse_loss(predicted_v, target_v)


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
 
    # 1. Active model in FP32 master weights, EMA model in BF16 on GPU (~360MB VRAM)
    model = MicroFlowDiT().to(device)
    ema_model = MicroFlowDiT().to(device=device)
    ema_model.load_state_dict(
        {k: v.to(dtype=torch.bfloat16) for k, v in model.state_dict().items()}
    )
    for param in ema_model.parameters():
        param.requires_grad = False
 
    optimizer = torch.optim.AdamW(
        build_param_groups(model, WEIGHT_DECAY),
        lr=LR,
        betas=BETAS,
        eps=ADAM_EPS,
    )
 
    # NOTE: step counts below are OPTIMIZER steps (i.e. post grad-accumulation),
    # not dataloader micro-batches. This is what WARMUP_STEPS / the cosine
    # schedule / EMA warmup are denominated in.
    steps_per_epoch = len(dataloader) // GRAD_ACCUM_STEPS
    total_steps = args.epochs * steps_per_epoch
    start_epoch = 0
    global_step = 0
 
    # 2. Checkpoint Loading happens before torch.compile
    if args.resume:
        if os.path.isfile(args.resume):
            print(f"Loading checkpoint '{args.resume}'...")
            checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
 
            clean_model_state = {
                k.replace("_orig_mod.", ""): v for k, v in checkpoint["model_state_dict"].items()
            }
            clean_ema_state = {
                k.replace("_orig_mod.", ""): v
                for k, v in checkpoint["ema_state_dict"].items()
            }
 
            model.load_state_dict(clean_model_state)
            ema_model.load_state_dict(clean_ema_state)
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
 
            start_epoch = checkpoint["epoch"] + 1
            global_step = checkpoint["global_step"]
            print(f"Resuming from epoch {start_epoch + 1} (optimizer step {global_step})")
        else:
            print(f"Checkpoint not found: {args.resume}, starting from scratch.")
 
    # 3. Compile active model after loading weights
    model = torch.compile(model)
 
    # 4. Generate BF16 unconditional tokens matching training autocast precision
    print("Pre-computing unconditional CLIP tokens and mask for CFG...")
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
    text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-large-patch14").to(device)
    text_encoder.eval()
 
    with torch.no_grad():
        empty_input = tokenizer([""], padding="max_length", max_length=77, return_tensors="pt")
        uncond_mask = empty_input["attention_mask"].to(device).float()
 
        uncond_tokens = text_encoder(
            input_ids=empty_input["input_ids"].to(device),
            attention_mask=uncond_mask,
        ).last_hidden_state.to(device=device, dtype=torch.bfloat16)
 
    del tokenizer, text_encoder
    torch.cuda.empty_cache()
    writer = SummaryWriter(log_dir=os.path.join(args.save_dir, "logs"))
 
    # 5. Fixed validation batch: same latents/text/t/noise every time we log,
    # so the loss you see is a clean signal instead of single-microbatch noise.
    val_iter = iter(dataloader)
    val_latents, val_text_tokens, val_masks = next(val_iter)
    val_latents = val_latents.to(device)
    val_text_tokens = val_text_tokens.to(device=device, dtype=torch.bfloat16)
    val_masks = val_masks.to(device)
    val_x0 = torch.randn_like(val_latents)
    val_t = torch.rand(val_latents.shape[0], device=device)
    del val_iter
 
    # Training Loop
    for epoch in range(start_epoch, args.epochs):
        model.train()
        epoch_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        micro_step = 0
 
        progress = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{args.epochs}")
 
        for latents, text_tokens, masks in progress:
            latents = latents.to(device, non_blocking=True)
            # Match dtype to uncond_tokens (BF16) to avoid slice assignment errors
            text_tokens = text_tokens.to(device=device, dtype=torch.bfloat16, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
 
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = compute_flow_matching_loss(
                    model, latents, text_tokens, masks, uncond_tokens, uncond_mask, device
                )
 
            if not torch.isfinite(loss):
                print(f"Non-finite loss at optimizer step {global_step}, skipping accumulation window.")
                optimizer.zero_grad(set_to_none=True)
                micro_step = 0
                accum_loss = 0.0
                continue
 
            (loss / GRAD_ACCUM_STEPS).backward()
            accum_loss += loss.item()
            micro_step += 1
 
            if micro_step < GRAD_ACCUM_STEPS:
                continue
 
            # Optimizer step (once per GRAD_ACCUM_STEPS micro-batches)
            lr_mult = get_lr_multiplier(global_step, total_steps)
            for group in optimizer.param_groups:
                group["lr"] = LR * lr_mult
 
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
 
            update_ema(ema_model, model, global_step, EMA_DECAY, EMA_WARMUP_STEPS)
 
            avg_micro_loss = accum_loss / GRAD_ACCUM_STEPS
            epoch_loss += avg_micro_loss
            global_step += 1
            micro_step = 0
            accum_loss = 0.0
 
            if global_step % LOG_EVERY == 0:
                writer.add_scalar("Training/Loss", avg_micro_loss, global_step)
                writer.add_scalar("Training/Learning_Rate", optimizer.param_groups[0]["lr"], global_step)
                writer.add_scalar("Grad Norm", grad_norm.item(), global_step)
 
                model.eval()
                with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    t_expand = val_t[:, None, None, None]
                    xt = (1.0 - t_expand) * val_x0 + t_expand * val_latents
                    target_v = val_latents - val_x0
                    pred_v = model(xt, val_t, val_text_tokens, val_masks)
                    val_loss = F.mse_loss(pred_v, target_v)
                writer.add_scalar("Validation/Fixed_Batch_Loss", val_loss.item(), global_step)
                model.train()
 
            progress.set_postfix({
                "loss": f"{avg_micro_loss:.4f}",
                "lr": f"{optimizer.param_groups[0]['lr']:.2e}",
            })
 
        avg_loss = epoch_loss / max(1, steps_per_epoch)
        print(f"Epoch {epoch + 1} Complete | Average Loss: {avg_loss:.4f}")
 
        raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
        checkpoint = {
            "epoch": epoch,
            "global_step": global_step,
            "model_state_dict": raw_model.state_dict(),
            "ema_state_dict": ema_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": avg_loss,
        }
 
        latest_path = os.path.join(args.save_dir, "latest.pt")
        torch.save(checkpoint, latest_path)
 
        ckpt_path = os.path.join(args.save_dir, f"epoch_{epoch + 1:03d}.pt")
        torch.save(checkpoint, ckpt_path)
        print(f"Saved checkpoint: {ckpt_path}")
 
 
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MicroFlowDiT")
    parser.add_argument("--h5_path", type=str, default="./midjourney_latents.h5")
    parser.add_argument("--save_dir", type=str, default="./checkpoints")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=20)
 
    args = parser.parse_args()
    train(args)