import os
import json
import gc
import psutil
import h5py
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from diffusers import AutoencoderKL
from torchvision import transforms
from tqdm import tqdm
from transformers import CLIPTextModel, CLIPTokenizer

IMAGE_DIR = "./data/midjourney_data/images"
METADATA_FILE = "./data/midjourney_data/metadata.jsonl"
OUTPUT_H5 = "./data/midjourney_latents.h5"

MAX_SAMPLES = 1000000
BATCH_SIZE = 64
NUM_WORKERS = 8
PREFETCH_FACTOR = 4

VAE_NAME = "stabilityai/sd-vae-ft-mse"
CLIP_NAME = "openai/clip-vit-large-patch14"
LATENT_SCALE = 0.18215


class CaptionImageDataset(Dataset):
    """
    Does only file I/O + transform here — this is what gets parallelized across
    worker processes. All GPU work (VAE/CLIP) stays in the main process.
    """

    def __init__(self, metadata_file, image_dir, max_samples, transform):
        self.image_dir = image_dir
        self.transform = transform
        self.items = []

        with open(metadata_file, "r", encoding="utf-8") as f:
            for line in f:
                if len(self.items) >= max_samples:
                    break
                try:
                    item = json.loads(line)
                    if item.get("image") and item.get("text"):
                        self.items.append((item["image"], str(item["text"])))
                except Exception:
                    continue

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        filename, caption = self.items[idx]
        image_path = os.path.join(self.image_dir, filename)
        try:
            with Image.open(image_path) as img:
                image_tensor = self.transform(img.convert("RGB"))
            return image_tensor, caption, True
        except Exception:
            # Flag as invalid rather than raising — a bad file shouldn't kill
            # a whole DataLoader worker. Filtered out in collate_fn below.
            return torch.zeros(3, 256, 256), "", False


def collate_fn(batch):
    images, captions, valid = zip(*batch)
    keep = [i for i, v in enumerate(valid) if v]
    num_invalid = len(batch) - len(keep)
    if not keep:
        return torch.empty(0), [], num_invalid
    images = torch.stack([images[i] for i in keep])
    captions = [captions[i] for i in keep]
    return images, captions, num_invalid


def write_to_h5(dsets, latents, tokens, masks):
    """Appends a new batch of processed tensors directly to the HDF5 file on disk."""
    dset_latents, dset_tokens, dset_mask = dsets
    current_size = dset_latents.shape[0]
    batch_size = latents.shape[0]
    new_size = current_size + batch_size

    dset_latents.resize(new_size, axis=0)
    dset_tokens.resize(new_size, axis=0)
    dset_mask.resize(new_size, axis=0)

    dset_latents[current_size:new_size] = latents.numpy()
    dset_tokens[current_size:new_size] = tokens.numpy()
    dset_mask[current_size:new_size] = masks.numpy()


def process_batch(images, captions, vae, tokenizer, text_encoder, device):
    """Pushes a batch through the frozen VAE and CLIP models, in fp16 autocast."""
    img_tensor = images.to(device, non_blocking=True)

    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
        posterior = vae.encode(img_tensor).latent_dist
        latents = posterior.mean * LATENT_SCALE

        text_inputs = tokenizer(
            captions,
            padding="max_length",
            max_length=77,
            truncation=True,
            return_tensors="pt",
        )
        text_inputs = {k: v.to(device, non_blocking=True) for k, v in text_inputs.items()}
        attention_mask = text_inputs["attention_mask"]

        token_embeddings = text_encoder(**text_inputs).last_hidden_state

    latents_cpu = latents.float().cpu()
    tokens_cpu = token_embeddings.float().cpu().half()
    masks_cpu = attention_mask.cpu().to(torch.uint8)

    return latents_cpu, tokens_cpu, masks_cpu


def prepare_latent_dataset():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if not os.path.exists(IMAGE_DIR):
        raise FileNotFoundError(f"Image directory not found: {IMAGE_DIR}")
    if not os.path.exists(METADATA_FILE):
        raise FileNotFoundError(f"Metadata file not found: {METADATA_FILE}")

    print("\nLoading VAE...")
    vae = AutoencoderKL.from_pretrained(VAE_NAME).to(device)
    vae.eval()
    for param in vae.parameters():
        param.requires_grad = False

    print("Loading CLIP...")
    tokenizer = CLIPTokenizer.from_pretrained(CLIP_NAME)
    text_encoder = CLIPTextModel.from_pretrained(CLIP_NAME).to(device)
    text_encoder.eval()
    for param in text_encoder.parameters():
        param.requires_grad = False

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])

    print("\nIndexing metadata...")
    dataset = CaptionImageDataset(METADATA_FILE, IMAGE_DIR, MAX_SAMPLES, transform)
    print(f"Indexed {len(dataset):,} candidate samples.")

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        prefetch_factor=PREFETCH_FACTOR if NUM_WORKERS > 0 else None,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(NUM_WORKERS > 0),
        collate_fn=collate_fn,
    )

    print("\nOpening HDF5 file...")
    with h5py.File(OUTPUT_H5, "w") as f:
        dset_latents = f.create_dataset(
            "latents", shape=(0, 4, 32, 32), maxshape=(None, 4, 32, 32),
            dtype="float32", chunks=True, compression="lzf"
        )
        dset_tokens = f.create_dataset(
            "text_tokens", shape=(0, 77, 768), maxshape=(None, 77, 768),
            dtype="float16", chunks=True, compression="lzf"
        )
        dset_mask = f.create_dataset(
            "attention_mask", shape=(0, 77), maxshape=(None, 77),
            dtype="uint8", chunks=True, compression="lzf"
        )
        h5_dsets = (dset_latents, dset_tokens, dset_mask)

        process = psutil.Process(os.getpid())
        total_processed, total_skipped = 0, 0
        progress = tqdm(total=len(dataset), desc="Encoding")

        with torch.no_grad():
            for images, captions, num_invalid in loader:
                if num_invalid:
                    total_skipped += num_invalid
                    progress.update(num_invalid)

                if images.shape[0] == 0:
                    continue

                try:
                    latents, tokens, masks = process_batch(
                        images, captions, vae, tokenizer, text_encoder, device
                    )
                    write_to_h5(h5_dsets, latents, tokens, masks)

                    batch_count = images.shape[0]
                    total_processed += batch_count
                    progress.update(batch_count)

                    if total_processed % 5000 < BATCH_SIZE:
                        gc.collect()
                        memory_gb = process.memory_info().rss / (1024 ** 3)
                        print(f"\nRAM usage: {memory_gb:.2f} GB")

                except torch.cuda.OutOfMemoryError:
                    print(f"\nOOM on batch of size {images.shape[0]} — lower BATCH_SIZE if this repeats.")
                    torch.cuda.empty_cache()
                    total_skipped += images.shape[0]
                    progress.update(images.shape[0])
                    continue
                except Exception as e:
                    print(f"\nSkipping batch: {e}")
                    total_skipped += images.shape[0]
                    progress.update(images.shape[0])
                    continue

        progress.close()

    print("\n" + "=" * 40)
    print(f"Successfully encoded: {total_processed:,}")
    print(f"Skipped: {total_skipped:,}")
    print(f"HDF5 saved to: {OUTPUT_H5}")
    print("=" * 40)


if __name__ == "__main__":
    prepare_latent_dataset()