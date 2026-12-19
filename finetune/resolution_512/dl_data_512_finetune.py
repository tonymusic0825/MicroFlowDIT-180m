"""Download the 512px fine-tuning dataset.

- Keeps 1 image per prompt block (the dataset has 4 images per prompt, in a row).
- Resizes the short side to 512 and centre-crops to 512x512. Skips images smaller than 512.
- Holds out ~0.2% of prompts for validation. All images with a held-out prompt go to
  val_metadata.jsonl, so no near-duplicate of a validation image ends up in training.
- Can be resumed: progress is saved after every image, and a restart jumps straight to
  the shard it was working on.

Run from the repo root:
    python finetune/resolution_512/dl_data_512_finetune.py
"""

import os
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")   # use more parallel connections for downloads
import json
import hashlib
from io import BytesIO

import pyarrow.parquet as pq
from PIL import Image
from huggingface_hub import HfApi, HfFileSystem, hf_hub_download

DATASET_NAME = "brivangl/midjourney-v6-llava"

OUTPUT_DIR = "./data/midjourney_512"
IMAGE_DIR = os.path.join(OUTPUT_DIR, "images")
TRAIN_METADATA = os.path.join(OUTPUT_DIR, "metadata.jsonl")
VAL_METADATA = os.path.join(OUTPUT_DIR, "val_metadata.jsonl")
TEMP_DIR = os.path.join(OUTPUT_DIR, "temp")
PROGRESS_FILE = os.path.join(OUTPUT_DIR, "progress.json")
OLD_PROGRESS_FILE = os.path.join(OUTPUT_DIR, "blocks_done.txt")  # from the first version

RESOLUTION = 512
MAX_IMAGES = 250_000      # train + val
VAL_EVERY = 500           # ~1 in 500 prompts goes to validation (~500 images)
JPEG_QUALITY = 95


def is_val_prompt(prompt):
    """Same prompt -> same answer every time (Python's hash() changes between runs, md5 doesn't)."""
    return int(hashlib.md5(prompt.encode("utf-8")).hexdigest(), 16) % VAL_EVERY == 0


def count_lines(path):
    if not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8") as f:
        return sum(1 for _ in f)


def get_parquet_urls():
    files = HfApi().list_repo_files(repo_id=DATASET_NAME, repo_type="dataset")
    paths = sorted(f for f in files if f.startswith("data/") and f.endswith(".parquet"))
    return [f"https://huggingface.co/datasets/{DATASET_NAME}/resolve/main/{p}" for p in paths]


def read_prompts_only(url):
    """Reads just the small 'prompt' column of a shard from Hugging Face, without
    downloading the images. Used to skip over shards that were finished in an earlier run."""
    path_in_repo = url.split("/resolve/main/", 1)[1]
    with HfFileSystem().open(f"datasets/{DATASET_NAME}/{path_in_repo}", "rb") as f:
        return pq.read_table(f, columns=["prompt"]).column("prompt").to_pylist()


def shard_path(url):
    """Where a shard is stored locally: data/midjourney_512/temp/data/<name>.parquet"""
    return os.path.join(TEMP_DIR, url.split("/resolve/main/", 1)[1])


def download(url, path):
    """Downloads with huggingface_hub, which fetches in parallel chunks (much faster than a
    single requests stream) and only moves the file into place once it is complete."""
    path_in_repo = url.split("/resolve/main/", 1)[1]
    hf_hub_download(repo_id=DATASET_NAME, repo_type="dataset", filename=path_in_repo,
                    local_dir=TEMP_DIR, force_download=True)


def resize_and_crop(image_bytes):
    """Returns a 512x512 RGB image, or None if the image is too small."""
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    w, h = image.size
    if min(w, h) < RESOLUTION:
        return None
    scale = RESOLUTION / min(w, h)
    new_w, new_h = round(w * scale), round(h * scale)
    image = image.resize((new_w, new_h), Image.Resampling.LANCZOS)
    left, top = (new_w - RESOLUTION) // 2, (new_h - RESOLUTION) // 2
    return image.crop((left, top, left + RESOLUTION, top + RESOLUTION))


def main():
    os.makedirs(IMAGE_DIR, exist_ok=True)
    os.makedirs(TEMP_DIR, exist_ok=True)

    # Resume support. progress.json remembers which shard we were in, plus the block counter
    # and last prompt at the start of that shard, so earlier shards don't need downloading again.
    progress = {"shard": 0, "block_at_shard_start": 0, "prompt_at_shard_start": None, "blocks_done": 0}
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE) as f:
            progress = json.load(f)
    elif os.path.exists(OLD_PROGRESS_FILE):     # first version only stored a block count: scan from shard 0
        with open(OLD_PROGRESS_FILE) as f:
            progress["blocks_done"] = int(f.read())

    blocks_done = progress["blocks_done"]
    block = progress["block_at_shard_start"]      # index of the current prompt block (also the filename)
    previous_prompt = progress["prompt_at_shard_start"]
    saved = count_lines(TRAIN_METADATA) + count_lines(VAL_METADATA)
    skipped = 0
    print(f"Already saved: {saved:,} images. Resuming at shard {progress['shard'] + 1}.")

    def save_progress():
        with open(PROGRESS_FILE, "w") as f:
            json.dump(progress, f)

    urls = get_parquet_urls()
    print(f"Found {len(urls)} Parquet shards.")

    with open(TRAIN_METADATA, "a", encoding="utf-8") as train_f, open(VAL_METADATA, "a", encoding="utf-8") as val_f:
        for shard_index, url in enumerate(urls):
            if shard_index < progress["shard"]:
                continue                               # finished in an earlier run
            if saved >= MAX_IMAGES:
                break

            if shard_index > progress["shard"]:        # starting a new shard: remember where it begins
                progress.update(shard=shard_index, block_at_shard_start=block,
                                prompt_at_shard_start=previous_prompt)
                save_progress()

            # Fast-forward: if every block in this shard was already handled in an earlier run,
            # count its blocks from the prompt column alone and skip the big download.
            if block < blocks_done:
                try:
                    end_block, end_prompt = block, previous_prompt
                    for p in read_prompts_only(url):
                        p = (p or "").strip()
                        if p and p != end_prompt:
                            end_prompt = p
                            end_block += 1
                    if end_block <= blocks_done:
                        print(f"Shard {shard_index + 1}/{len(urls)} already done, skipping.")
                        block, previous_prompt = end_block, end_prompt
                        continue
                except Exception as e:
                    print(f"Couldn't read prompts only ({e}), downloading the shard instead.")

            print(f"\nShard {shard_index + 1}/{len(urls)} | saved: {saved:,}/{MAX_IMAGES:,}")
            path = shard_path(url)
            if not os.path.exists(path):
                download(url, path)

            try:
                parquet = pq.ParquetFile(path)
            except Exception:                          # broken leftover file: download it again
                print("Shard file is broken, downloading it again...")
                os.remove(path)
                download(url, path)
                parquet = pq.ParquetFile(path)
            for batch in parquet.iter_batches(batch_size=64, columns=["image", "prompt"]):
                for image_data, prompt in zip(batch.column("image"), batch.column("prompt")):
                    prompt = (prompt.as_py() or "").strip()

                    # Only the first row of each 4-image block (the prompt changes between blocks)
                    if not prompt or prompt == previous_prompt:
                        continue
                    previous_prompt = prompt

                    if saved >= MAX_IMAGES:
                        break
                    index = block
                    block += 1
                    if index < blocks_done:
                        continue                     # resuming: already processed last time

                    try:
                        data = image_data.as_py()
                        image_bytes = data.get("bytes") if isinstance(data, dict) else data
                        image = resize_and_crop(image_bytes)
                    except Exception as e:
                        print(f"Skipping broken image: {e}")
                        image = None
                    if image is None:
                        skipped += 1
                        continue

                    filename = f"{index:06d}.jpg"
                    image.save(os.path.join(IMAGE_DIR, filename), "JPEG", quality=JPEG_QUALITY)
                    line = json.dumps({"image": filename, "text": prompt}, ensure_ascii=False) + "\n"
                    out_f = val_f if is_val_prompt(prompt) else train_f
                    out_f.write(line)
                    out_f.flush()
                    saved += 1
                    progress["blocks_done"] = block     # saved after every image, so Ctrl+C is safe
                    save_progress()

                if saved >= MAX_IMAGES:
                    break

            if saved < MAX_IMAGES:
                os.remove(path)              # keep a half-used shard so a bigger MAX_IMAGES can continue from it

    print(f"\nDone. Skipped {skipped:,} small/broken images this run.")
    print(f"Totals: {count_lines(TRAIN_METADATA):,} train, {count_lines(VAL_METADATA):,} val -> {OUTPUT_DIR}")


if __name__ == "__main__":
    main()