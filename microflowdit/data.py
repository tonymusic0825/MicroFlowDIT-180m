import argparse
import json
import h5py
import torch
import matplotlib.pyplot as plt
from torch.utils.data import Dataset
from diffusers import AutoencoderKL

def create_hdf5_dataset(h5_path, latents_list, text_tokens_list):
    """
    Creates an HDF5 file optimized for fast streaming of pre-encoded features.
    latents: [N, 4, 32, 32]
    text_tokens_list: [N, 77, 768]
    """
    with h5py.File(h5_path, 'w') as f:
        f.create_dataset("latents", data=latents_list.numpy(), chunks=True, compression="gzip")
        f.create_dataset("text_tokens", data=text_tokens_list.numpy(), chunks=True, compression="gzip")
        print(f"Successfully saved dataset to {h5_path} with {len(latents_list)} samples")


class HDF5LatentDataset(Dataset):
    def __init__(self, h5_path):
        super().__init__()
        self.h5_path = h5_path
        self.file = None

    def _init_db(self):
        if self.file is None:
            self.file = h5py.File(self.h5_path, 'r')
            self.latents = self.file['latents']
            self.text_tokens = self.file['text_tokens']
            self.masks = self.file['attention_mask']

    def __len__(self):
        with h5py.File(self.h5_path, 'r') as f:
            return len(f['latents'])

    def __getitem__(self, idx):
        self._init_db()
        
        latent = torch.from_numpy(self.latents[idx]).float()
        text_token = torch.from_numpy(self.text_tokens[idx]).float()
        mask = torch.from_numpy(self.masks[idx]).float()

        return latent, text_token, mask


def visualize_hdf5(h5_path, metadata_path, num_samples=3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = HDF5LatentDataset(h5_path)
    
    print(f"Total samples in dataset: {len(dataset)}")
    
    # Fetch the corresponding prompts from the JSONL file
    prompts = []
    try:
        with open(metadata_path, 'r', encoding='utf-8') as f:
            for line in f:
                item = json.loads(line)
                if item.get("text"):
                    prompts.append(item["text"])
                if len(prompts) >= num_samples:
                    break
    except Exception as e:
        print(f"Could not load metadata: {e}")
        prompts = ["Prompt unavailable"] * num_samples
        
    print(f"Loading VAE to decode latents back to RGB...\n")
    
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(device)
    vae.eval()

    fig, axes = plt.subplots(1, num_samples, figsize=(5 * num_samples, 5))
    if num_samples == 1:
        axes = [axes]

    for i in range(num_samples):
        latent, text_token, mask = dataset[i]
        
        # Print the text and verify tensor shapes
        token_mean = text_token.mean().item()
        short_prompt = prompts[i][:100] + "..." if len(prompts[i]) > 100 else prompts[i]
        
        print(f"Sample {i}:")
        print(f"  - Prompt:            {short_prompt}")
        print(f"  - Text Tokens Shape: {text_token.shape} | Mean: {token_mean:.4f}")
        print(f"  - Latent Shape:      {latent.shape}\n")
        
        # Decode Latent to Image
        latent_batch = latent.unsqueeze(0).to(device)
        latent_batch = latent_batch / 0.18215
        
        with torch.no_grad():
            decoded_img = vae.decode(latent_batch).sample
            
        decoded_img = (decoded_img / 2 + 0.5).clamp(0, 1)
        img_np = decoded_img.squeeze(0).permute(1, 2, 0).cpu().numpy()
        
        axes[i].imshow(img_np)
        axes[i].set_title(f"Sample {i}")
        axes[i].axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify and visualize HDF5 latent datasets.")
    parser.add_argument("--h5_path", type=str, default="./data/midjourney_latents.h5", help="Path to the HDF5 file")
    parser.add_argument("--jsonl_path", type=str, default="./data/midjourney_data/metadata.jsonl", help="Path to the JSONL metadata")
    parser.add_argument("--samples", type=int, default=3, help="Number of samples to decode and display")
    
    args = parser.parse_args()
    
    visualize_hdf5(args.h5_path, args.jsonl_path, args.samples)