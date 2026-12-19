"""Encode the 512px fine-tuning images into HDF5 files for training.

Reads what dl_data_512_finetune.py made and writes two files:
    data/midjourney_512_latents.h5       (training set)
    data/midjourney_512_val_latents.h5   (held-out validation set)

Each file has the same three datasets as the 256 version, so the existing
HDF5LatentDataset can read it:
    latents          [N, 4, 64, 64]  float16  (VAE mean x 0.18215)
    text_tokens      [N, 77, 768]    float16  (CLIP last hidden state)
    attention_mask   [N, 77]         uint8

Can be resumed: if it's stopped, run it again and it continues where it left off.
"""

import os
import json

import h5py
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from diffusers import AutoencoderKL
from transformers import CLIPTextModel, CLIPTokenizer

DATA_DIR = "./data/midjourney_512"
IMAGE_DIR = os.path.join(DATA_DIR, "images")
JOBS = [
    (os.path.join(DATA_DIR, "metadata.jsonl"),         "./data/midjourney_512_latents.h5"),
    (os.path.join(DATA_DIR, "val_metadata.jsonl"),     "./data/midjourney_512_val_latents.h5"),
]

RESOLUTION = 512
LATENT_SIZE = RESOLUTION // 8
BATCH_SIZE = 8           
NUM_WORKERS = 8

VAE_NAME = "stabilityai/sd-vae-ft-mse"
CLIP_NAME = "openai/clip-vit-large-patch14"
LATENT_SCALE = 0.18215


class ImageCaptionDataset(Dataset):
    """Loads images in DataLoader worker processes. All GPU work stays in the main process."""

    def __init__(self, items):
        self.items = items     

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        filename, caption = self.items[idx]
        try:
            with Image.open(os.path.join(IMAGE_DIR, filename)) as img:
                img = img.convert("RGB")
                if img.size != (RESOLUTION, RESOLUTION):
                    raise ValueError(f"unexpected size {img.size}")
                # [H, W, 3] uint8 -> [3, H, W] float in [-1, 1]
                x = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float() / 127.5 - 1.0
            return x, caption, True
        except Exception as e:
            print(f"\nSkipping {filename}: {e}")
            return torch.zeros(3, RESOLUTION, RESOLUTION), "", False


def collate(batch):
    images, captions, ok = zip(*batch)
    keep = [i for i, good in enumerate(ok) if good]
    if not keep:
        return torch.empty(0), [], len(batch)
    return torch.stack([images[i] for i in keep]), [captions[i] for i in keep], len(batch)


def read_metadata(path):
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            if item.get("image") and item.get("text"):
                items.append((item["image"], str(item["text"])))
    return items


def open_h5(path):
    """Opens (or creates) the output file. Returns the file and how far a previous run got."""
    f = h5py.File(path, "a")
    if "latents" not in f:
        f.create_dataset("latents", shape=(0, 4, LATENT_SIZE, LATENT_SIZE),
                         maxshape=(None, 4, LATENT_SIZE, LATENT_SIZE), dtype="float16",
                         chunks=(1, 4, LATENT_SIZE, LATENT_SIZE), compression="lzf")
        f.create_dataset("text_tokens", shape=(0, 77, 768), maxshape=(None, 77, 768), dtype="float16",
                         chunks=(1, 77, 768), compression="lzf")
        f.create_dataset("attention_mask", shape=(0, 77), maxshape=(None, 77), dtype="uint8",
                         chunks=(1, 77), compression="lzf")
        f.attrs["rows_done"] = 0     
        f.attrs["items_done"] = 0     

    # If a previous run stopped in the middle of a write, drop the half-written rows.
    rows = int(f.attrs["rows_done"])
    for name in ("latents", "text_tokens", "attention_mask"):
        f[name].resize(rows, axis=0)
    return f, rows, int(f.attrs["items_done"])


@torch.no_grad()
def encode(images, captions, vae, tokenizer, text_encoder, device):
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        latents = vae.encode(images.to(device, non_blocking=True)).latent_dist.mean * LATENT_SCALE

        tokens = tokenizer(captions, padding="max_length", max_length=77, truncation=True, return_tensors="pt")
        tokens = {k: v.to(device) for k, v in tokens.items()}
        text = text_encoder(**tokens).last_hidden_state

    return (latents.float().cpu().half().numpy(),
            text.float().cpu().half().numpy(),
            tokens["attention_mask"].cpu().to(torch.uint8).numpy())


def run_job(metadata_path, h5_path, vae, tokenizer, text_encoder, device):
    print(f"\n=== {metadata_path} -> {h5_path}")
    items = read_metadata(metadata_path)
    f, rows, items_done = open_h5(h5_path)
    print(f"{len(items):,} images in metadata, {rows:,} already encoded.")

    remaining = items[items_done:]
    if not remaining:
        print("Already complete.")
        f.close()
        return

    loader = DataLoader(ImageCaptionDataset(remaining), batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=NUM_WORKERS, pin_memory=True, collate_fn=collate)

    try:
        for images, captions, n_items in tqdm(loader, desc="Encoding", unit="batch"):
            if len(captions) > 0:
                latents, text, mask = encode(images, captions, vae, tokenizer, text_encoder, device)
                n = len(latents)
                for name, data in (("latents", latents), ("text_tokens", text), ("attention_mask", mask)):
                    f[name].resize(rows + n, axis=0)
                    f[name][rows:rows + n] = data
                rows += n
            items_done += n_items
            f.attrs["rows_done"] = rows
            f.attrs["items_done"] = items_done
    finally:
        f.close()

    print(f"Done: {rows:,} samples in {h5_path} ({len(items) - rows:,} skipped).")


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available: encoding 250k images at 512 on a CPU would take days.")
    device = torch.device("cuda")

    print("Loading VAE and CLIP...")
    vae = AutoencoderKL.from_pretrained(VAE_NAME).to(device).eval()
    tokenizer = CLIPTokenizer.from_pretrained(CLIP_NAME)
    text_encoder = CLIPTextModel.from_pretrained(CLIP_NAME).to(device).eval()

    for metadata_path, h5_path in JOBS:
        run_job(metadata_path, h5_path, vae, tokenizer, text_encoder, device)


if __name__ == "__main__":
    main()