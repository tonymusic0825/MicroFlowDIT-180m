import os
import platform
import subprocess
import argparse
import tempfile
import numpy as np

import torch
import matplotlib.pyplot as plt
from diffusers import AutoencoderKL
from transformers import CLIPTokenizer, CLIPTextModel

from microflowdit.model import MicroFlowDiT


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16
    print(f"Using device: {device} | Seed: {args.seed}")
    
    print("Loading VAE...")
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(device)
    vae.eval()

    print("Loading CLIP...")
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
    text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-large-patch14").to(device)
    text_encoder.eval()

    # Pre-compute unconditional embeddings once
    with torch.no_grad():
        empty_input = tokenizer([""], padding="max_length", max_length=77, return_tensors="pt")
        uncond_mask = empty_input["attention_mask"].to(device).float()
        uncond_embed = text_encoder(
            input_ids=empty_input["input_ids"].to(device),
            attention_mask=uncond_mask,
        ).last_hidden_state.to(device=device, dtype=dtype)

    # Pre-compute text embeddings for all prompts to save time inside the loop
    cond_embeds = {}
    cond_masks = {}
    with torch.no_grad():
        for p in args.prompts:
            cond_tokens = tokenizer(
                p, padding="max_length", max_length=77, truncation=True, return_tensors="pt"
            )
            cond_mask = cond_tokens["attention_mask"].to(device).float()
            cond_embed = text_encoder(
                input_ids=cond_tokens["input_ids"].to(device),
                attention_mask=cond_mask
            ).last_hidden_state.to(device=device, dtype=dtype)
            
            cond_embeds[p] = cond_embed
            cond_masks[p] = cond_mask

    # Generate the exact same starting noise once for all prompts and epochs
    torch.manual_seed(args.seed)
    base_latents = torch.randn(1, 4, 32, 32, device=device, dtype=dtype)
    
    dt = 1.0 / args.steps
    model = MicroFlowDiT().to(device)
    
    # Dictionary to hold the generated images: results[prompt][epoch] = img_array
    results = {p: {} for p in args.prompts}

    # Outer loop: Load each checkpoint only once to save time and VRAM
    for ep in args.epochs:
        ckpt_path = os.path.join(args.checkpoint_dir, f"epoch_{ep:03d}.pt")
        print(f"\n--- Loading Epoch {ep} ---")
        
        if not os.path.exists(ckpt_path):
            print(f"Skipping {ckpt_path} (File not found)")
            continue

        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
        
        # clean_state_dict = {
        #     k.replace("_orig_mod.", ""): v 
        #     for k, v in checkpoint["model_state_dict"].items()
        # }
        
        clean_state_dict = {
            k.replace("_orig_mod.", ""): v 
            for k, v in checkpoint["ema_state_dict"].items()
        }
        
        model.load_state_dict(clean_state_dict, strict=True)
        model.to(dtype=dtype)
        model.eval()

        # Inner loop: Generate all prompts for the loaded model
        for p in args.prompts:
            print(f"\nGenerating: '{p}' (Epoch {ep})")
            
            cond_embed = cond_embeds[p]
            cond_mask = cond_masks[p]
            
            # Clone the pristine base latent for this specific generation
            latents = base_latents.clone()

            with torch.no_grad():
                for step in range(args.steps):
                    t_val = step / args.steps
                    t_next_val = (step + 1) / args.steps
                    
                    t_tensor = torch.full((1,), t_val, device=device, dtype=torch.float32)
                    t_next_tensor = torch.full((1,), t_next_val, device=device, dtype=torch.float32)

                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        v_cond_1 = model(latents, t_tensor, cond_embed, cond_mask)
                        v_uncond_1 = model(latents, t_tensor, uncond_embed, uncond_mask)
                    
                    v_1 = v_uncond_1 + args.cfg * (v_cond_1 - v_uncond_1)

                    if step == args.steps - 1:
                        latents = latents + v_1 * dt
                    else:
                        latent_temp = latents + v_1 * dt
                        
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            v_cond_2 = model(latent_temp, t_next_tensor, cond_embed, cond_mask)
                            v_uncond_2 = model(latent_temp, t_next_tensor, uncond_embed, uncond_mask)
                        
                        v_2 = v_uncond_2 + args.cfg * (v_cond_2 - v_uncond_2)
                        v_heun = (v_1 + v_2) / 2.0
                        latents = latents + v_heun * dt
                    
                    print(f"\rStep {step + 1}/{args.steps}", end="")

            # Decode the completed latent
            with torch.no_grad():
                scaled_latent = (latents / 0.18215).to(torch.float32)
                decoded = vae.decode(scaled_latent).sample
                decoded = (decoded / 2.0 + 0.5).clamp(0, 1)
                img_np = decoded[0].permute(1, 2, 0).cpu().numpy()
                results[p][ep] = img_np

    print("\n\nRendering 2D progression grid...")
    num_prompts = len(args.prompts)
    num_epochs = len(args.epochs)
    
    fig, axes = plt.subplots(num_prompts, num_epochs, figsize=(4 * num_epochs, 4 * num_prompts))
    
    # Handle edge case if only 1 prompt or 1 epoch is provided
    axes = np.atleast_2d(axes)
    if num_prompts == 1 and num_epochs > 1:
        axes = axes.T 
        
    for i, p in enumerate(args.prompts):
        for j, ep in enumerate(args.epochs):
            ax = axes[i, j]
            
            if ep in results[p]:
                ax.imshow(results[p][ep])
            else:
                # Black square if the checkpoint was missing
                ax.imshow(np.zeros((256, 256, 3)))
                
            ax.axis("off")  # Completely disables ticks, spines, labels, and padding
                
    # Remove all spacing between rows and columns
    plt.subplots_adjust(wspace=0.02, hspace=0.02, left=0, right=1, bottom=0, top=1)
    
    system = platform.system()

    if system == "Windows":
        plt.show()
    else:
        fd, temp_path = tempfile.mkstemp(suffix=".png")
        os.close(fd)

        # Save tightly with zero padding around the edges
        plt.savefig(temp_path, bbox_inches='tight', pad_inches=0, dpi=150, facecolor='black')

        try:
            print(f"\nPress Ctrl+C to close the viewer...\n")
            subprocess.run(["chafa", "-f", "sixels", temp_path])
        except KeyboardInterrupt:
            pass
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test DiT progression across prompts and epochs")
    
    default_prompts = [
        "A full-body photograph of a red sports car parked on a road", 
        "A full-body photograph of a golden retriever standing on four legs", 
        "A close-up photograph of a fluffy orange cat looking at the camera", 
        "A small bird perched on a tree branch", 
        "A full-body photograph of a person standing outdoors", 
        "A photograph of a wooden house with a triangular roof"
    ]

    # default_prompts = [
    #     "A red car", 
    #     "A dog", 
    #     "A cat", 
    #     "A bird", 
    #     "A person", 
    #     "A house"
    # ]

    parser.add_argument("--prompts", type=str, nargs='+', default=default_prompts, help="List of text prompts")
    parser.add_argument("--epochs", type=int, nargs='+', default=[1, 5, 10, 15, 20, 25, 31], help="Epoch checkpoints to load")
    parser.add_argument("--checkpoint_dir", type=str, default="./checkpoints", help="Directory of checkpoints")
    parser.add_argument("--steps", type=int, default=40, help="Number of solver steps")
    parser.add_argument("--cfg", type=float, default=3.0, help="Classifier-Free Guidance scale")
    parser.add_argument("--seed", type=int, default=1112, help="Random seed for latent initialization")
    
    args = parser.parse_args()
    main(args)