import os
import json
import requests
import pyarrow.parquet as pq

from PIL import Image
from io import BytesIO
from tqdm import tqdm
from huggingface_hub import HfApi

DATASET_NAME = "brivangl/midjourney-v6-llava"

OUTPUT_DIR = "./data/midjourney_data"
IMAGE_DIR = os.path.join(OUTPUT_DIR, "images")
METADATA_FILE = os.path.join(OUTPUT_DIR, "metadata.jsonl")
TEMP_DIR = os.path.join(OUTPUT_DIR, "temp")

MAX_IMAGES = 1000000
JPEG_QUALITY = 90
START_SHARD = 0

def get_parquet_files():
    api = HfApi()
    
    files = api.list_repo_files(repo_id=DATASET_NAME, repo_type="dataset")
    
    parquet_files = [f for f in files if f.startswith("data/") and f.endswith(".parquet")]
    
    urls = []
    for file_path in parquet_files:
        url = f"https://huggingface.co/datasets/{DATASET_NAME}/resolve/main/{file_path}"
        urls.append(url)
        
    return sorted(urls)


def download_file(url, path):
    print(f"\nDownloading:")
    print(url)

    with requests.get(url, stream=True) as response:
        response.raise_for_status()
        total_size = int(response.headers.get("content-length", 0))

        with open(path, "wb") as f:
            with tqdm(
                total=total_size,
                unit="B",
                unit_scale=True,
                desc="Parquet",
            ) as progress:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        progress.update(len(chunk))


def get_existing_count():
    if not os.path.exists(METADATA_FILE):
        return 0

    with open(METADATA_FILE, "r", encoding="utf-8") as f:
        return sum(1 for _ in f)


def process_parquet(parquet_path, metadata_file, current_count):
    parquet = pq.ParquetFile(parquet_path)
    
    schema_names = parquet.schema.names
    text_col = next((col for col in ["text", "prompt", "caption"] if col in schema_names), None)
    
    if not text_col:
        print(f"\nCould not find a prompt column! Available columns: {schema_names}")
        return current_count

    print(f"\nProcessing {parquet.metadata.num_rows:,} rows (using '{text_col}' for captions)...")

    for batch in parquet.iter_batches(batch_size=32, columns=["image", text_col]):
        images = batch.column("image")
        prompts = batch.column(text_col)

        for i in range(len(images)):

            if current_count >= MAX_IMAGES:
                return current_count

            image_data = images[i]
            prompt = prompts[i].as_py()

            if prompt is None:
                continue

            prompt = str(prompt).strip()
            if not prompt:
                continue

            try:
                py_image_data = image_data.as_py()

                if isinstance(py_image_data, dict):
                    image_bytes = py_image_data.get("bytes")
                else:
                    image_bytes = py_image_data

                if not image_bytes:
                    continue

                image = Image.open(BytesIO(image_bytes)).convert("RGB")

                width, height = image.size

                if width < height:
                    new_width = 256
                    new_height = int(height * 256 / width)
                else:
                    new_height = 256
                    new_width = int(width * 256 / height)

                image = image.resize((new_width, new_height), Image.Resampling.BILINEAR)

                # Center crop.
                left = (new_width - 256) // 2
                top = (new_height - 256) // 2
                image = image.crop((left, top, left + 256, top + 256))

                filename = f"{current_count:06d}.jpg"
                image_path = os.path.join(IMAGE_DIR, filename)
                
                image.save(image_path, "JPEG", quality=JPEG_QUALITY)

                metadata_file.write(
                    json.dumps(
                        {"image": filename, "text": prompt},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                metadata_file.flush()

                current_count += 1
                image.close()

            except Exception as e:
                print(f"\nSkipping image: {e}")

    return current_count


def main():
    os.makedirs(IMAGE_DIR, exist_ok=True)
    os.makedirs(TEMP_DIR, exist_ok=True)

    existing_count = get_existing_count()
    print(f"Existing images: {existing_count:,}")

    if existing_count >= MAX_IMAGES:
        print("Dataset already complete.")
        return

    print("\nGetting Parquet file list...")
    parquet_files = get_parquet_files()
    print(f"Found {len(parquet_files)} Parquet files.")

    current_count = existing_count

    with open(METADATA_FILE, "a", encoding="utf-8") as metadata_file:
        for shard_index, parquet_url in enumerate(parquet_files):

            if shard_index < START_SHARD:
                continue

            if current_count >= MAX_IMAGES:
                break

            filename = os.path.basename(parquet_url.split("?")[0])
            parquet_path = os.path.join(TEMP_DIR, filename)

            print(f"\n{'=' * 70}")
            print(f"Shard {shard_index + 1} / {len(parquet_files)}")
            print(f"Images: {current_count:,} / {MAX_IMAGES:,}")
            print(f"{'=' * 70}")

            if not os.path.exists(parquet_path):
                download_file(parquet_url, parquet_path)
            else:
                print("Parquet shard already downloaded.")

            current_count = process_parquet(parquet_path, metadata_file, current_count)
            print(f"\nProcessed images: {current_count:,}")

            # Delete the large temporary shard.
            os.remove(parquet_path)
            print("Deleted temporary Parquet shard.")

    print(f"\nFinished: {current_count:,} images.")


if __name__ == "__main__":
    main()