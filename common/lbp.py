"""LBP descriptors and nearest-neighbour distance metrics."""

from __future__ import annotations

import numpy as np
from PIL import Image
from skimage.feature import local_binary_pattern


def _histogram(gray: np.ndarray, radius: int) -> np.ndarray:
    points = 8 * radius
    codes = local_binary_pattern(gray, points, radius, method="uniform")
    hist, _ = np.histogram(codes, bins=np.arange(points + 3), range=(0, points + 2))
    hist = hist.astype(np.float64)
    total = hist.sum()
    return hist / total if total else hist


def _gray(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("L"), dtype=np.uint8)


def _regions(image: Image.Image, grid: int) -> list[Image.Image]:
    width, height = image.size
    return [
        image.crop((x * width // grid, y * height // grid,
                    (x + 1) * width // grid, (y + 1) * height // grid))
        for y in range(grid)
        for x in range(grid)
    ]


def descriptor(
    image: Image.Image,
    mode: str = "global",
    radius: int = 1,
    color: str = "gray",
) -> np.ndarray:
    """Compute global, grid, pyramid or multi-radius LBP features."""
    if color not in {"gray", "mosaic", "per-channel"}:
        raise ValueError(f"Unknown color mode: {color}")
    if mode not in {"global", "grid2", "grid3", "grid4", "pyramid", "multi-radius"}:
        raise ValueError(f"Unknown descriptor mode: {mode}")
    if radius < 1:
        raise ValueError("radius must be positive")

    source = image.convert("RGB")
    planes = [source.getchannel(channel) for channel in ("R", "G", "B")]
    if color == "gray":
        channels = [source.convert("L")]
    elif color == "mosaic":
        mosaic = Image.new("L", (source.width * len(planes), source.height))
        for index, plane in enumerate(planes):
            mosaic.paste(plane, (index * source.width, 0))
        channels = [mosaic]
    else:
        channels = planes
    radii = (1, 2, 3) if mode == "multi-radius" else (radius,)
    grids = {
        "global": (1,),
        "grid2": (2,),
        "grid3": (3,),
        "grid4": (4,),
        "pyramid": (1, 2),
        "multi-radius": (1,),
    }[mode]

    parts: list[np.ndarray] = []
    for channel in channels:
        for current_radius in radii:
            for grid in grids:
                parts.extend(
                    _histogram(_gray(region), current_radius)
                    for region in _regions(channel, grid)
                )
    return np.concatenate(parts)


def distance(left: np.ndarray, right: np.ndarray, metric: str) -> float:
    eps = 1e-12
    if metric == "l1":
        return float(np.abs(left - right).sum())
    if metric == "l2":
        return float(np.linalg.norm(left - right))
    if metric == "chi2":
        return float(0.5 * np.sum((left - right) ** 2 / (left + right + eps)))
    if metric == "intersection":
        return float(1.0 - np.minimum(left, right).sum())
    if metric == "bhattacharyya":
        coefficient = np.sqrt(np.maximum(left * right, 0)).sum()
        return float(np.sqrt(max(0.0, 1.0 - min(1.0, coefficient))))
    if metric == "cosine":
        denominator = np.linalg.norm(left) * np.linalg.norm(right)
        return float(1.0 - np.dot(left, right) / denominator) if denominator else 1.0
    if metric == "hellinger":
        return float(np.linalg.norm(np.sqrt(left) - np.sqrt(right)) / np.sqrt(2.0))
    raise ValueError(f"Unknown distance metric: {metric}")


METRICS = ("l1", "l2", "chi2", "intersection", "bhattacharyya", "cosine", "hellinger")
