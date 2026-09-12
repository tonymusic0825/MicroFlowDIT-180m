import os
import json
import gc
import psutil
import h5py
import torch
from PIL import Image
from diffusers import AutoencoderKL
from torchvision import transforms
from tqdm import tqdm
from transformers import CLIPTextModel, CLIPTokenizer

# --- CONFIGURATION ---
IMAGE_DIR = "./midjourney_data/images"
METADATA_FILE = "./midjourney_data/metadata.jsonl"
OUTPUT_H5 = "./midjourney_latents.h5"

MAX_SAMPLES = 500000
BATCH_SIZE = 8  # Fully saturates the RTX 5070

VAE_NAME = "stabilityai/sd-vae-ft-mse"
CLIP_NAME = "openai/clip-vit-large-patch14"
LATENT_SCALE = 0.18215


def write_to_h5(dsets, latents, tokens, masks):
    """Appends a new batch of processed tensors directly to the HDF5 file on disk."""
    dset_latents, dset_tokens, dset_mask = dsets
    current_size = dset_latents.shape[0]
    batch_size = latents.shape[0]
    new_size = current_size + batch_size

    # Expand the HDF5 dataset dimensions
    dset_latents.resize(new_size, axis=0)
    dset_tokens.resize(new_size, axis=0)
    dset_mask.resize(new_size, axis=0)

    # Write from RAM to Disk
    dset_latents[current_size:new_size] = latents.numpy()
    dset_tokens[current_size:new_size] = tokens.numpy()
    dset_mask[current_size:new_size] = masks.numpy()


def process_batch(images, captions, vae, tokenizer, text_encoder, device):
    """Pushes a batch through the frozen VAE and CLIP models."""
    img_tensor = torch.stack(images).to(device)

    # VAE Encoding (Image to Latents)
    posterior = vae.encode(img_tensor).latent_dist
    latents = posterior.mean * LATENT_SCALE

    # CLIP Encoding (Text to Embeddings)
    text_inputs = tokenizer(
        captions,
        padding="max_length",
        max_length=77,
        truncation=True,
        return_tensors="pt",
    )
    
    text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
    attention_mask = text_inputs["attention_mask"]
    
    token_embeddings = text_encoder(**text_inputs).last_hidden_state

    # Move everything to CPU and downcast to save RAM/Disk space
    latents_cpu = latents.cpu()
    tokens_cpu = token_embeddings.cpu().half()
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

    print("\nOpening HDF5 file...")
    with h5py.File(OUTPUT_H5, "w") as f:
        
        # Let HDF5 auto-calculate optimal chunking for fast reads during training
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
        image_batch, caption_batch = [], []
        total_processed, total_skipped = 0, 0

        print("\nProcessing local dataset...")
        
        # Opens the metadata file and reads one line at a time (Flat RAM)
        with open(METADATA_FILE, "r", encoding="utf-8") as metadata_file:
            progress = tqdm(total=MAX_SAMPLES, desc="Encoding")

            with torch.no_grad():
                for line in metadata_file:
                    if total_processed + total_skipped >= MAX_SAMPLES:
                        break

                    try:
                        item = json.loads(line)
                        image_filename = item["image"]
                        caption = item["text"]
                        image_path = os.path.join(IMAGE_DIR, image_filename)

                        if not os.path.exists(image_path) or not caption:
                            total_skipped += 1
                            progress.update(1)
                            continue

                        # Load image -> Tensor -> Close Image
                        with Image.open(image_path) as img:
                            image_tensor = transform(img.convert("RGB"))

                        image_batch.append(image_tensor)
                        caption_batch.append(str(caption))

                        # Process when batch is full
                        if len(image_batch) >= BATCH_SIZE:
                            latents, tokens, masks = process_batch(
                                image_batch, caption_batch, vae, tokenizer, text_encoder, device
                            )

                            write_to_h5(h5_dsets, latents, tokens, masks)

                            batch_count = len(image_batch)
                            total_processed += batch_count
                            progress.update(batch_count)

                            image_batch.clear()
                            caption_batch.clear()

                            # Periodic garbage collection reporting
                            if total_processed % 1000 < BATCH_SIZE:
                                gc.collect()
                                if device.type == "cuda":
                                    torch.cuda.empty_cache()
                                memory_gb = process.memory_info().rss / (1024 ** 3)
                                print(f"\nRAM usage: {memory_gb:.2f} GB")

                    except Exception as e:
                        print(f"\nSkipping {item.get('image', 'unknown')}: {e}")
                        total_skipped += 1
                        progress.update(1)
                        
                        image_batch.clear()
                        caption_batch.clear()
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                            
                        continue

            # Process final remainder batch if it didn't perfectly hit BATCH_SIZE
            if len(image_batch) > 0:
                try:
                    latents, tokens, masks = process_batch(
                        image_batch, caption_batch, vae, tokenizer, text_encoder, device
                    )
                    write_to_h5(h5_dsets, latents, tokens, masks)
                    
                    batch_count = len(image_batch)
                    total_processed += batch_count
                    progress.update(batch_count)
                except Exception as e:
                    print(f"\nError processing final batch: {e}")

            progress.close()

    print("\n" + "="*40)
    print(f"Successfully encoded: {total_processed:,}")
    print(f"Skipped: {total_skipped:,}")
    print(f"HDF5 saved to: {OUTPUT_H5}")
    print("="*40)


if __name__ == "__main__":
    prepare_latent_dataset()