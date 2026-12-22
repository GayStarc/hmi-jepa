"""Local frozen DINOv3 with a factual-image-only spatial PCA projection."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from ..registry import ENCODER_REGISTRY


DEFAULT_CHECKPOINT = Path.home() / ".cache/dinov3-vits16-pretrain-lvd1689m"


@ENCODER_REGISTRY.register("dinov3_vits16_frozen")
class FrozenDINOv3(nn.Module):
    """Return CLS and row-major patch tokens. No registers enter either descriptor."""

    def __init__(
        self, checkpoint=DEFAULT_CHECKPOINT, image_size=160, latent_dim=48, autocast=False, *, backbone=None
    ):
        super().__init__()
        if backbone is None:
            from transformers import AutoModel

            backbone = AutoModel.from_pretrained(str(checkpoint), local_files_only=True)
        self.backbone = backbone.eval().requires_grad_(False)
        config = backbone.config
        self.width = config.hidden_size
        self.prefix = 1 + config.num_register_tokens
        self.patch_size = config.patch_size
        if image_size % self.patch_size:
            raise ValueError("Image must contain a whole patch grid")
        self.image_size, self.latent_dim = image_size, latent_dim
        self.autocast = autocast
        self.grid_size = image_size // self.patch_size
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])
        v = torch.linspace(-1.0, 1.0, self.grid_size)
        y, x = torch.meshgrid(v, v, indexing="ij")
        self.register_buffer("xy", torch.stack((x, y), -1).reshape(-1, 2))
        k = min(32, self.width)
        self.register_buffer("patch_mean", torch.zeros(self.width))
        self.register_buffer("directions", torch.eye(self.width, k))
        desc_dim = self.width + 6 * k
        if not 0 < latent_dim <= desc_dim:
            raise ValueError("Invalid descriptor width")
        self.register_buffer("center", torch.zeros(desc_dim))
        self.register_buffer("projection", torch.eye(desc_dim, latent_dim))

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def split_tokens(self, sequence):
        if sequence.shape[1:] != (self.prefix + self.grid_size**2, self.width):
            raise ValueError("Unexpected DINOv3 prefix or spatial grid")
        return sequence[:, 0].float(), sequence[:, self.prefix :].float()

    @torch.no_grad()
    def extract(self, obs):
        size = (self.image_size, self.image_size)
        if obs.shape[-2:] != size:
            obs = F.interpolate(obs, size, mode="bilinear", align_corners=False, antialias=True)
        pixels = (obs - self.mean) / self.std
        with torch.autocast(
            device_type=obs.device.type, dtype=torch.float16, enabled=obs.is_cuda and self.autocast
        ):
            sequence = self.backbone(pixel_values=pixels, return_dict=False)[0]
        return self.split_tokens(sequence)

    def descriptor(self, cls, patches):
        # Signed responses of the principal patch directions locate moving
        # structures without segmentations, colors, physical labels or boxes.
        scores = (patches - self.patch_mean) @ self.directions
        mass = torch.cat((scores, -scores), -1).relu().square().transpose(1, 2)
        energy = mass.sum(-1, keepdim=True)
        position = mass @ self.xy / (energy + 1e-5)
        moments = torch.cat((position * 4, energy.log1p()), -1)
        return torch.cat((cls, moments.flatten(1)), -1)

    @torch.no_grad()
    def fit_projection(self, cls, patches):
        """Fit only on factual training parents. Temper whitening for small eigenvalues."""
        if len(cls) < self.latent_dim:
            raise ValueError("Need at least latent_dim factual parents")
        samples = patches.flatten(0, 1)[::4].float()
        self.patch_mean.copy_(samples.mean(0))
        centered = samples - self.patch_mean
        _, v = torch.linalg.eigh((centered.T @ centered).double())
        self.directions.copy_(v[:, -self.directions.size(1) :])
        x = torch.cat([self.descriptor(c, p) for c, p in zip(cls.split(256), patches.split(256))])
        self.center.copy_(x.mean(0))
        x = (x - self.center).double()
        values, v = torch.linalg.eigh((x.T @ x) / len(x))
        values = values[-self.latent_dim :].clamp_min(1e-7)
        self.projection.copy_(v[:, -self.latent_dim :] / values.sqrt() * 0.5)

    def project(self, cls, patches):
        return (self.descriptor(cls, patches) - self.center) @ self.projection

    def encode_with_spatial(self, obs):
        cls, patches = self.extract(obs)
        return self.project(cls, patches), patches

    def encode_spatial(self, obs):
        return self.extract(obs)[1]

    def forward(self, obs):
        return self.encode_with_spatial(obs)[0]


def spatial_maps(gate, z, b, changes, grid):
    """Linear RMS innovation, per-token retention ratio and retained energy.

    The displayed numerator is exactly the quantity pooled by SpatialResidualGate.
    No alternative outcome or contact label enters the calculation.
    """
    if grid * grid != changes.shape[1]:
        raise ValueError("Misaligned patch map")
    expected = gate.energy(torch.cat((z, b), -1)).clamp(-12, 8).exp()
    kept = changes.minimum(expected)
    ratio = kept / changes.clamp_min(1e-8)
    return tuple(t.reshape(-1, grid, grid) for t in (changes, ratio, kept))
