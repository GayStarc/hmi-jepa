"""Fast vectorized NumPy RGB rendering primitives and dynamic visual distractors."""

from __future__ import annotations

from typing import Optional, Tuple
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=8)
def make_grid(size: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return normalized [-1, 1] x, y meshgrids of shape [size, size]."""
    coords = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    xx, yy = np.meshgrid(coords, coords)
    xx.flags.writeable = yy.flags.writeable = False
    return xx, yy


def blank_canvas(size: int, bg_rgb: Tuple[float, float, float]) -> np.ndarray:
    img = np.empty((size, size, 3), dtype=np.float32)
    img[..., 0] = bg_rgb[0]
    img[..., 1] = bg_rgb[1]
    img[..., 2] = bg_rgb[2]
    return img


def apply_dynamic_distractor(
    img: np.ndarray,
    rng: Optional[np.random.Generator],
    strength: float = 0.28,
) -> np.ndarray:
    """Apply frame-independent random low-frequency texture + brightness jitter."""
    if rng is None:
        return img
    h, w, _ = img.shape
    xx, yy = make_grid(h)
    freq_x = float(rng.uniform(1.5, 5.0))
    freq_y = float(rng.uniform(1.5, 5.0))
    phase = float(rng.uniform(0.0, 2.0 * np.pi))
    pattern = 0.5 * (
        np.sin(freq_x * np.pi * xx + phase) * np.cos(freq_y * np.pi * yy - 0.5 * phase)
    )
    color = rng.uniform(-1.0, 1.0, size=(1, 1, 3)).astype(np.float32)
    brightness = float(rng.uniform(-0.12, 0.12))
    out = img + strength * pattern[..., None] * color + brightness
    return np.clip(out, 0.0, 1.0)


def draw_circle(
    img: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    color: Tuple[float, float, float],
    outline: Optional[Tuple[float, float, float]] = None,
) -> None:
    dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
    mask = dist2 <= radius ** 2
    img[mask] = color
    if outline is not None:
        ring = (dist2 <= (radius * 1.15) ** 2) & (~mask)
        img[ring] = outline


def draw_ring(
    img: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    thickness: float,
    color: Tuple[float, float, float],
) -> None:
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    mask = np.abs(dist - radius) <= thickness
    img[mask] = color


def draw_rect(
    img: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
    cx: float,
    cy: float,
    half_w: float,
    half_h: float,
    color: Tuple[float, float, float],
) -> None:
    mask = (np.abs(xx - cx) <= half_w) & (np.abs(yy - cy) <= half_h)
    img[mask] = color


def draw_segment(
    img: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    thickness: float,
    color: Tuple[float, float, float],
) -> None:
    dx, dy = x1 - x0, y1 - y0
    denom = dx * dx + dy * dy + 1e-8
    t = np.clip(((xx - x0) * dx + (yy - y0) * dy) / denom, 0.0, 1.0)
    px = x0 + t * dx
    py = y0 + t * dy
    dist2 = (xx - px) ** 2 + (yy - py) ** 2
    img[dist2 <= thickness ** 2] = color
