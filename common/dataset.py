"""Read the shared manifest and load six-view composite images."""

from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "manifest.csv"


def read_manifest(path: Path = MANIFEST) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {path}. Run 01-objets3d-lbp/prepare_manifest.py first."
        )
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    required = {"object_id", "category", "split", "mesh_path", "image_path"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"{path} must contain columns: {', '.join(sorted(required))}")
    return rows


def image_path(row: dict[str, str]) -> Path:
    path = Path(row["image_path"])
    return path if path.is_absolute() else ROOT / path


def load_composite(row: dict[str, str]) -> Image.Image:
    path = image_path(row)
    if not path.is_file():
        raise FileNotFoundError(
            f"Composite not found: {path}. Run 01-objets3d-lbp/render_multiview.py."
        )
    return Image.open(path).convert("RGB")
