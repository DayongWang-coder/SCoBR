from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class DepthStats:
    width: int
    height: int
    total_pixels: int
    valid_pixels: int
    valid_ratio: float
    min_mm: float | None
    median_mm: float | None
    max_mm: float | None

    def to_dict(self) -> dict:
        return asdict(self)


def load_depth_tiff(path: str | Path) -> np.ndarray:
    """Load a single-channel depth TIFF without converting its numeric range."""
    path = Path(path)
    with Image.open(path) as image:
        depth = np.asarray(image)
    if depth.ndim == 3 and depth.shape[2] == 1:
        depth = depth[..., 0]
    if depth.ndim != 2:
        raise ValueError(f"Depth image must be single-channel, got shape {depth.shape}: {path}")
    if not np.issubdtype(depth.dtype, np.number):
        raise ValueError(f"Depth image must be numeric, got {depth.dtype}: {path}")
    return depth


def valid_depth_mask(
    depth: np.ndarray, min_mm: float = 200.0, max_mm: float = 1500.0
) -> np.ndarray:
    if min_mm < 0 or max_mm <= min_mm:
        raise ValueError("Expected 0 <= min_mm < max_mm")
    depth_f = depth.astype(np.float32, copy=False)
    return np.isfinite(depth_f) & (depth_f >= min_mm) & (depth_f <= max_mm)


def normalize_depth(
    depth: np.ndarray, min_mm: float = 200.0, max_mm: float = 1500.0
) -> tuple[np.ndarray, np.ndarray]:
    """Return normalized metric depth and a separate validity mask.

    Invalid pixels are set to zero in the normalized plane, but remain
    distinguishable through the returned validity mask.
    """
    mask = valid_depth_mask(depth, min_mm=min_mm, max_mm=max_mm)
    normalized = np.zeros(depth.shape, dtype=np.float32)
    normalized[mask] = (depth.astype(np.float32, copy=False)[mask] - min_mm) / (
        max_mm - min_mm
    )
    return normalized, mask.astype(np.float32)


def inspect_depth(
    depth: np.ndarray, min_mm: float = 200.0, max_mm: float = 1500.0
) -> DepthStats:
    mask = valid_depth_mask(depth, min_mm=min_mm, max_mm=max_mm)
    values = depth.astype(np.float32, copy=False)[mask]
    height, width = depth.shape
    valid_pixels = int(mask.sum())
    total_pixels = int(mask.size)
    return DepthStats(
        width=width,
        height=height,
        total_pixels=total_pixels,
        valid_pixels=valid_pixels,
        valid_ratio=valid_pixels / total_pixels if total_pixels else 0.0,
        min_mm=float(values.min()) if valid_pixels else None,
        median_mm=float(np.median(values)) if valid_pixels else None,
        max_mm=float(values.max()) if valid_pixels else None,
    )

