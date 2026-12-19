import math
import torch
import torch.nn as nn

# ================================================ 
# Spatial Tokenization & 2D Positional Encoding 
# We're using VAE latents thus we must flatten and 
# add positional embedding for our transformer 
# ================================================

def get_2d_sincos_pos_embed(embed_dim, grid_size, base_grid_size=16):
    """Generates a 2D sine-cosine positional embedding grid."""
    assert embed_dim % 4 == 0

    scale = base_grid_size / grid_size
    grid_h = torch.arange(grid_size, dtype=torch.float32) * scale
    grid_w = torch.arange(grid_size, dtype=torch.float32) * scale
    grid = torch.meshgrid(grid_h, grid_w, indexing="ij")

    pos_dim = embed_dim // 4
    omega = torch.arange(pos_dim, dtype=torch.float32)
    omega = 1.0 / (10000.0 ** (omega / pos_dim))

    out_h = torch.einsum("m,d->md", grid[0].reshape(-1), omega)
    out_w = torch.einsum("m,d->md", grid[1].reshape(-1), omega)

    pos_embed = torch.cat(
        [
            torch.sin(out_h),
            torch.cos(out_h),
            torch.sin(out_w),
            torch.cos(out_w),
        ],
        dim=1
    )
    
    return pos_embed


class PatchEmbedder(nn.Module):
    """Slices 4-channel VAE latents into a sequence of transformer tokens."""
    def __init__(self, in_channels=4, hidden_size=768, patch_size=2):
        super().__init__()
        self.proj = nn.Conv2d(
            in_channels,
            hidden_size,
            kernel_size=patch_size,
            stride=patch_size
        )

    def forward(self, x):
        x = self.proj(x)
        x = x.flatten(2)
        x = x.transpose(1, 2)
        return x


class TimestepEmbedder(nn.Module):
    """Converts a scalar timestep into a continuous sinusoidal embedding."""
    def __init__(self, hidden_size=768):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size)
        )
        self.hidden_size = hidden_size

    def forward(self, t):
        half_dim = self.hidden_size // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half_dim, device=t.device, dtype=torch.float32)
            / half_dim
        )
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(embedding)


# ================================================ 
# DiT Model 
# We make sure to use AdaLN instead of LayerNorm 
# Cross attention for CLIP text tokens
# ================================================

def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class DiTBlock(nn.Module):
    """Transformer block featuring Self-Attention, Cross-Attention, and MLP with AdaLN-Zero."""
    def __init__(self, hidden_size=768, num_heads=12, mlp_ratio=4.0):
        super().__init__()
        
        # Self-attention components
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(embed_dim=hidden_size, num_heads=num_heads, batch_first=True)

        # Cross-attention components for CLIP text tokens
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.cross_attn = nn.MultiheadAttention(embed_dim=hidden_size, num_heads=num_heads, batch_first=True)

        # Feed-forward MLP components
        self.norm3 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_hidden_dim, hidden_size)
        )

        # AdaLN-Zero: 3 layers x (shift, scale, gate) = 9 modulation vectors
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 9 * hidden_size, bias=True)
        )

        nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.adaLN_modulation[-1].bias, 0)

    def forward(self, x, c, text_tokens, mask=None):
        (
            shift_msa, scale_msa, gate_msa,
            shift_cross, scale_cross, gate_cross,
            shift_mlp, scale_mlp, gate_mlp
        ) = self.adaLN_modulation(c).chunk(9, dim=1)

        # Modulated Self-Attention
        normed = modulate(self.norm1(x), shift_msa, scale_msa)
        attn_out, _ = self.attn(normed, normed, normed, need_weights=False)
        x = x + gate_msa.unsqueeze(1) * attn_out

        # Modulated Cross-Attention
        normed = modulate(self.norm2(x), shift_cross, scale_cross)
        cross_out, _ = self.cross_attn(
            query=normed, 
            key=text_tokens, 
            value=text_tokens, 
            key_padding_mask=(
                ~mask.bool()
                if mask is not None
                else None
            ),
            need_weights=False)
        x = x + gate_cross.unsqueeze(1) * cross_out

        # Modulated MLP
        normed = modulate(self.norm3(x), shift_mlp, scale_mlp)
        mlp_out = self.mlp(normed)
        x = x + gate_mlp.unsqueeze(1) * mlp_out

        return x


class FinalLayer(nn.Module):
    """Maps final token representations back to raw patch values."""
    def __init__(self, hidden_size=768, patch_size=2, out_channels=4):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

        nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.linear.weight, 0)
        nn.init.constant_(self.linear.bias, 0)

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


class MicroFlowDiT(nn.Module):
    """The complete ~130M parameter Diffusion Transformer model."""
    def __init__(self, in_channels=4, hidden_size=768, depth=12, num_heads=12, patch_size=2, latent_size=32):
        super().__init__()
        self.patch_embed = PatchEmbedder(in_channels, hidden_size, patch_size)
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.patch_size = patch_size
        self.latent_size = latent_size

        grid_size = latent_size // patch_size
        num_patches = grid_size ** 2

        pos_embed = get_2d_sincos_pos_embed(hidden_size, grid_size)
        self.register_buffer("pos_embed", pos_embed.unsqueeze(0), persistent=False)

        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_heads) for _ in range(depth)
        ])

        self.final_layer = FinalLayer(hidden_size, patch_size, in_channels)

        self.patch_size = patch_size
        self.grid_size = grid_size
        self.num_patches = num_patches

    def forward(self, x, t, text_tokens, mask=None):
        # 1. Spatial Tokenization & Positional Embedding Injection
        x = self.patch_embed(x)
        x = x + self.pos_embed

        # 2. Timestep Conditioning Preparation
        c = self.t_embedder(t)

        # 3. Transformer Processing Blocks
        for block in self.blocks:
            x = block(x, c, text_tokens, mask)

        # 4. Final Normalization & Linear Projection
        x = self.final_layer(x, c)

        # 5. Unpatchify Back to Spatial Latent Tensor [Batch, 4, 32, 32]
        batch_size = x.shape[0]
        x = x.reshape(batch_size, self.grid_size, self.grid_size, self.patch_size, self.patch_size, 4)
        x = x.permute(0, 5, 1, 3, 2, 4)
        x = x.reshape(batch_size, 4, self.latent_size, self.latent_size)

        return x