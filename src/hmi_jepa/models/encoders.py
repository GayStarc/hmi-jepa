"""64x64 visual encoders: VanillaCNN, CoordConvCNN, PatchViTTiny, and PixelAE."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..registry import ENCODER_REGISTRY


def _append_coord_channels(x: torch.Tensor) -> torch.Tensor:
    """Append normalized (x, y) coordinate channels in [-1, 1] to [B, C, H, W]."""
    b, _, h, w = x.shape
    ys = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype)
    xs = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    coords = torch.stack([xx, yy], dim=0).unsqueeze(0).expand(b, -1, -1, -1)
    return torch.cat([x, coords], dim=1)


class _ConvEncoderBase(nn.Module):
    """4-block strided CNN for 64x64 RGB images."""

    def __init__(
        self,
        in_channels: int = 3,
        latent_dim: int = 256,
        use_coordconv: bool = False,
        base_channels: int = 32,
        bounded_output: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.latent_dim = int(latent_dim)
        self.use_coordconv = bool(use_coordconv)
        self.bounded_output = bool(bounded_output)

        c0 = self.in_channels + (2 if self.use_coordconv else 0)
        c = int(base_channels)
        self.conv = nn.Sequential(
            nn.Conv2d(c0, c, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(4, c),
            nn.GELU(),
            nn.Conv2d(c, c * 2, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, c * 2),
            nn.GELU(),
            nn.Conv2d(c * 2, c * 4, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, c * 4),
            nn.GELU(),
            nn.Conv2d(c * 4, c * 4, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, c * 4),
            nn.GELU(),
        )
        # 64 -> 32 -> 16 -> 8 -> 4 => 4x4 spatial map
        self.spatial_channels = c * 4
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.spatial_channels * 4 * 4, self.latent_dim),
            nn.LayerNorm(self.latent_dim),
        )

    def encode_spatial(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_coordconv:
            x = _append_coord_channels(x)
        return self.conv(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat_map = self.encode_spatial(x)
        if feat_map.shape[-2:] != (4, 4):
            feat_map = F.adaptive_avg_pool2d(feat_map, (4, 4))
        z = self.proj(feat_map)
        if self.bounded_output:
            z = torch.sigmoid(z)
        return z


@ENCODER_REGISTRY.register("vanilla_cnn")
class VanillaCNN(_ConvEncoderBase):
    def __init__(self, in_channels: int = 3, latent_dim: int = 256, base_channels: int = 32, bounded_output: bool = False) -> None:
        super().__init__(
            in_channels=in_channels,
            latent_dim=latent_dim,
            use_coordconv=False,
            base_channels=base_channels,
            bounded_output=bounded_output,
        )


@ENCODER_REGISTRY.register("coord_cnn")
class CoordConvCNN(_ConvEncoderBase):
    def __init__(self, in_channels: int = 3, latent_dim: int = 256, base_channels: int = 32, bounded_output: bool = False) -> None:
        super().__init__(
            in_channels=in_channels,
            latent_dim=latent_dim,
            use_coordconv=True,
            base_channels=base_channels,
            bounded_output=bounded_output,
        )


@ENCODER_REGISTRY.register("patch_vit_tiny")
class PatchViTTiny(nn.Module):
    """3-layer Patch-ViT-Tiny backbone on 64x64 RGB images (8x8 patches -> 64 tokens)."""

    def __init__(
        self,
        in_channels: int = 3,
        latent_dim: int = 256,
        embed_dim: int = 128,
        patch_size: int = 8,
        depth: int = 3,
        num_heads: int = 4,
        image_size: int = 64,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.embed_dim = int(embed_dim)
        self.patch_size = int(patch_size)
        grid = image_size // patch_size
        self.num_patches = grid * grid
        self.patch_embed = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, embed_dim) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(encoder_layer, num_layers=depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Sequential(
            nn.Linear(embed_dim, latent_dim),
            nn.LayerNorm(latent_dim),
        )

    def encode_spatial(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2)
        tokens = tokens + self.pos_embed[:, : tokens.shape[1], :]
        return self.norm(self.blocks(tokens))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.encode_spatial(x)
        pooled = tokens.mean(dim=1)
        return self.head(pooled)


@ENCODER_REGISTRY.register("pixel_ae")
class PixelAE(nn.Module):
    """Pixel-reconstruction Autoencoder baseline (sensitive to dynamic visual distractors)."""

    def __init__(self, in_channels: int = 3, latent_dim: int = 256, base_channels: int = 32) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.encoder = VanillaCNN(in_channels=in_channels, latent_dim=latent_dim, base_channels=base_channels)
        c = int(base_channels)
        self.fc_dec = nn.Linear(latent_dim, c * 4 * 4 * 4)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(c * 4, c * 4, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(c * 4, c * 2, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(c * 2, c, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(c, in_channels, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )
        self._base_c = c

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def encode_spatial(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder.encode_spatial(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc_dec(z).view(z.shape[0], self._base_c * 4, 4, 4)
        return self.decoder(h)

    def reconstruction_loss(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        recon = self.decode(z)
        return F.mse_loss(recon, x), z


@ENCODER_REGISTRY.register("coord_moments")
class CoordConvMoments(CoordConvCNN):
    """CoordConv with a soft spatial-moment skip for small, saturated RGB regions.

    Six opponent colors plus light/dark responses. No segmentation masks or
    environment-specific templates. Shared by all methods in the fast benchmark.
    """
    def __init__(self, latent_dim=48, base_channels=16, image_size=64):
        if latent_dim <= 24:
            raise ValueError("At least one learned dimension is required")
        super().__init__(latent_dim=latent_dim-24, base_channels=base_channels)
        self.latent_dim = latent_dim
        v = torch.linspace(-1, 1, image_size)
        y, x = torch.meshgrid(v, v, indexing="ij")
        self.register_buffer("grid", torch.stack([x, y]).flatten(1).T.contiguous())
        # Primary and complementary colors, followed by luminance and its inverse.
        rgb = torch.eye(3)*1.5 - .5
        gray = torch.ones(1, 3)/3
        self.register_buffer("colors", torch.cat([rgb, -rgb, gray, -gray])[:, :, None, None])
        self.register_buffer("threshold", torch.tensor([-.08]*6 + [-.65, .22]))

    def from_spatial(self, obs, spatial):
        response = F.linear(obs.flatten(2).transpose(1, 2), self.colors.flatten(1), self.threshold).relu().square().transpose(1, 2)
        mass = response.sum(-1, keepdim=True)
        center = (response @ self.grid) / (mass + 1e-4)
        moments = torch.cat((center * 3, torch.log1p(mass)*.25), -1)
        return torch.cat((self.proj(spatial), moments.flatten(1)), -1)

    def forward(self, x):
        return self.from_spatial(x, self.encode_spatial(x))
