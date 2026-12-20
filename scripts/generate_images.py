import os
import re
import platform
from datetime import datetime
import subprocess
import argparse
import tempfile

import torch
from PIL import Image
from diffusers import AutoencoderKL
from transformers import CLIPTokenizer, CLIPTextModel

from microflowdit.model import MicroFlowDiT


def display_with_matplotlib(pil_image, is_gif=False, frames=None):
    """Windows path: chafa/sixels generally isn't available there, so just
    show the image(s) directly in a matplotlib window instead. Works straight
    off the in-memory PIL image(s), no temp file needed."""
    import matplotlib.pyplot as plt

    if is_gif and frames:
        import matplotlib.animation as animation

        fig, ax = plt.subplots()
        ax.axis("off")
        im = ax.imshow(frames[0])

        def update(i):
            im.set_data(frames[i])
            return [im]

        # Keep a reference so it isn't garbage-collected before plt.show() renders it
        anim = animation.FuncAnimation(
            fig, update, frames=len(frames), interval=100, blit=True
        )
        print("\nClose the plot window to return to the prompt...\n")
        plt.show()
    else:
        plt.figure()
        plt.imshow(pil_image)
        plt.axis("off")
        print("\nClose the plot window to return to the prompt...\n")
        plt.show()


def output_path(prompt, out_dir, seed, ext):
    """<prompt>_seed<seed>_<timestamp>.<ext>, so repeated prompts never overwrite each other
    and the seed is always there to reproduce the image."""
    os.makedirs(out_dir, exist_ok=True)
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", prompt).strip("_")[:50] or "image"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join(out_dir, f"{slug}_seed{seed}_{timestamp}.{ext}")


def save_image(image, prompt, out_dir, seed):
    """Saves the final image as a PNG."""
    path = output_path(prompt, out_dir, seed, "png")
    image.save(path)
    print(f"Saved image to: {path}")
    return path


def save_gif(frames, prompt, out_dir, seed):
    """Saves the generation frames as a GIF."""
    path = output_path(prompt, out_dir, seed, "gif")

    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=100
    )
    print(f"Saved GIF to: {path}")
    return path


def display_and_delete(pil_image, is_gif=False, frames=None):
    """Saves to a temporary file, displays via Chafa, and immediately deletes it."""
    if platform.system() == "Windows":
        display_with_matplotlib(pil_image, is_gif=is_gif, frames=frames)
        return

    suffix = ".gif" if is_gif else ".png"
    
    # Create a temporary file descriptor
    fd, temp_path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    
    try:
        if is_gif and frames:
            frames[0].save(
                temp_path,
                save_all=True,
                append_images=frames[1:],
                duration=100,
                loop=0
            )
        else:
            pil_image.save(temp_path)

        print("\nPress Ctrl+C to close the image viewer and return to the prompt...\n")
        subprocess.run(["chafa", "-f", "kitty", temp_path])
        
    except KeyboardInterrupt:
        print("\nDisplay closed.")
    finally:
        # Guarantee the file is wiped from the disk
        if os.path.exists(temp_path):
            os.remove(temp_path)


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Use bfloat16 for inference to match our training script and save VRAM
    dtype = torch.bfloat16
    
    print("Loading VAE...")
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(device)
    vae.eval()

    print("Loading CLIP...")
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
    text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-large-patch14").to(device)
    text_encoder.eval()

    print("Loading MicroFlowDiT...")
    model = MicroFlowDiT(latent_size=args.res // 8).to(device)

    print(f"Loading checkpoint: {args.checkpoint}")
    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"\nCheckpoint not found: {args.checkpoint}")

    checkpoint_data = torch.load(args.checkpoint, map_location=device, weights_only=False)

    # Load the smoothed EMA weights for the best visual quality
    # if "ema_state_dict" in checkpoint_data:
    #     clean_state_dict = {
    #         k.replace("_orig_mod.", ""): v 
    #         for k, v in checkpoint_data["ema_state_dict"].items()
    #     }
    # else:
    #     clean_state_dict = {
    #         k.replace("_orig_mod.", ""): v 
    #         for k, v in checkpoint_data["model_state_dict"].items()
    #     }

    # print("Bypassing EMA: Loading active model weights...")
    clean_state_dict = {
        k.replace("_orig_mod.", ""): v 
        for k, v in checkpoint_data["ema_state_dict"].items()
    }

    model.load_state_dict(clean_state_dict, strict=True)
    model.to(dtype=dtype)
    model.eval()
    print("Checkpoint loaded successfully.")

    # Pre-compute the correct unconditional CLIP tokens (NOT zeros)
    with torch.no_grad():
        empty_input = tokenizer([""], padding="max_length", max_length=77, return_tensors="pt")
        uncond_mask = empty_input["attention_mask"].to(device).float()
        uncond_embed = text_encoder(
            input_ids=empty_input["input_ids"].to(device),
            attention_mask=uncond_mask,
        ).last_hidden_state.to(device=device, dtype=dtype)

    with torch.no_grad():
        while True:
            user_input = input("\nEnter your prompt (or 'q' to quit): ")
            
            if user_input.lower() == "q":
                break
            if not user_input.strip():
                continue

            cond_tokens = tokenizer(
                user_input,
                padding="max_length",
                max_length=77,
                truncation=True,
                return_tensors="pt"
            )
            
            cond_mask = cond_tokens["attention_mask"].to(device).float()
            cond_embed = text_encoder(
                input_ids=cond_tokens["input_ids"].to(device),
                attention_mask=cond_mask
            ).last_hidden_state.to(device=device, dtype=dtype)

            # Standard Flow Matching noise initialization
            # Seeding if applied
            seed = args.seed if args.seed is not None else torch.randint(0, 2**31 - 1, (1,)).item()
            generator = torch.Generator().manual_seed(seed)   
            latents = torch.randn(1, 4, args.res // 8, args.res // 8, generator=generator).to(device=device, dtype=dtype)

            def latent_to_pil(current_latent):
                scaled_latent = (current_latent / 0.18215).to(torch.float32)
                decoded = vae.decode(scaled_latent).sample
                decoded = (decoded / 2.0 + 0.5).clamp(0, 1)
                img_np = decoded[0].permute(1, 2, 0).cpu().numpy()
                img_np = (img_np * 255).astype("uint8")
                return Image.fromarray(img_np).resize((args.res, args.res), Image.Resampling.NEAREST)

            # Collect frames if we're either displaying or saving the GIF
            collect_frames = args.gif or args.save_gif

            frames = []
            if collect_frames:
                frames.append(latent_to_pil(latents))

            print(f"\nGenerating: '{user_input}' | Steps: {args.steps} | CFG: {args.cfg} | Shift: {args.shift} | Seed: {seed}")

            # Heun's 2nd-Order Solver
            for step in range(args.steps):
                t_val = shift_t(step / args.steps, args.shift)
                t_next_val = shift_t((step + 1) / args.steps, args.shift)
                dt = t_next_val - t_val
                
                t_tensor = torch.full((1,), t_val, device=device, dtype=torch.float32)
                t_next_tensor = torch.full((1,), t_next_val, device=device, dtype=torch.float32)

                # Wrap the first evaluation in autocast
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    v_cond_1 = model(latents, t_tensor, cond_embed, cond_mask)
                    v_uncond_1 = model(latents, t_tensor, uncond_embed, uncond_mask)
                
                v_1 = v_uncond_1 + args.cfg * (v_cond_1 - v_uncond_1)

                if step == args.steps - 1:
                    latents = latents + v_1 * dt
                else:
                    latent_temp = latents + v_1 * dt
                    
                    # Wrap the second evaluation in autocast
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        v_cond_2 = model(latent_temp, t_next_tensor, cond_embed, cond_mask)
                        v_uncond_2 = model(latent_temp, t_next_tensor, uncond_embed, uncond_mask)
                    
                    v_2 = v_uncond_2 + args.cfg * (v_cond_2 - v_uncond_2)

                    v_heun = (v_1 + v_2) / 2.0
                    latents = latents + v_heun * dt

                if collect_frames:
                    frames.append(latent_to_pil(latents))

                print(f"\rStep {step + 1}/{args.steps}", end="")

            print("\nGeneration complete!")
            
            final_img = latent_to_pil(latents)

            if args.save_gif:
                save_gif(frames, user_input, args.out_dir, seed)
            if args.save_image:
                save_image(final_img, user_input, args.out_dir, seed)

            # Display and instantly delete based on arguments
            if args.gif:
                display_and_delete(final_img, is_gif=True, frames=frames)
            elif args.display:
                display_and_delete(final_img, is_gif=False)

def shift_t(t, shift):
    """SD3-style timestep shift. Here t=0 is noise and t=1 is data."""
    sigma = 1.0 - t                                     # noise level
    sigma = shift * sigma / (1.0 + (shift - 1.0) * sigma)
    return 1.0 - sigma


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MicroFlowDiT Inference")
    parser.add_argument("--checkpoint", type=str, default="./checkpoints/latest.pt", help="Path to checkpoint")
    parser.add_argument("--steps", type=int, default=80, help="Number of solver steps")
    parser.add_argument("--cfg", type=float, default=5.0, help="Classifier-Free Guidance scale")
    parser.add_argument("-g", "--gif", action="store_true", help="Display a GIF of the generation process")
    parser.add_argument("-sg", "--save-gif", action="store_true", help="Save a GIF of the generation process to --out-dir")
    parser.add_argument("-sd", "--save-image", action="store_true", help="Save the final image as a PNG to --out-dir")
    parser.add_argument("-d", "--display", action="store_true", help="Show the final image in the terminal")
    parser.add_argument("--out-dir", type=str, default="./my_gifs", help="Directory to save GIFs and images into")
    parser.add_argument("--res", type=int, default=256, choices=[256, 512], help="Image resolution")
    parser.add_argument("--shift", type=float, default=None, help="Timestep shift (default: 1.0 at 256, 2.0 at 512)")
    parser.add_argument("--seed", type=int, default=None, help="Seed for reproducible images (default: random each time)")

    args = parser.parse_args()

    if args.shift is None:
        args.shift = 1.0 if args.res == 256 else 2.0

    main(args)