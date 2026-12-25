"""Render mesh files into six-view 768x128 image composites."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pyrender
import trimesh
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.dataset import ROOT, read_manifest


SIZE = 128
VIEWS = (
    ("face", np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0])),
    ("dos", np.array([0.0, 0.0, -1.0]), np.array([0.0, 1.0, 0.0])),
    ("droite", np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),
    ("gauche", np.array([-1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),
    ("dessus", np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, -1.0])),
    ("dessous", np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
)


def camera_pose(direction: np.ndarray, up: np.ndarray, distance: float) -> np.ndarray:
    forward = -direction / np.linalg.norm(direction)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    camera_up = np.cross(right, forward)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((right, camera_up, -forward))
    pose[:3, 3] = direction * distance
    return pose


def render(mesh_path: Path, output_path: Path) -> None:
    loaded = trimesh.load(mesh_path, force="scene")
    geometries = loaded.dump(concatenate=False) if isinstance(loaded, trimesh.Scene) \
        else [loaded]
    if not geometries:
        raise ValueError(f"No mesh geometry found in {mesh_path}")
    combined = trimesh.util.concatenate(geometries)
    if combined.vertices.size == 0:
        raise ValueError(f"Mesh has no vertices: {mesh_path}")
    combined.apply_translation(-combined.bounding_box.centroid)
    extent = float(np.max(combined.extents))
    if not np.isfinite(extent) or extent <= 0:
        raise ValueError(f"Mesh has invalid dimensions: {mesh_path}")
    combined.apply_scale(1.5 / extent)
    mesh = pyrender.Mesh.from_trimesh(combined, smooth=False)
    camera = pyrender.PerspectiveCamera(yfov=np.pi / 4.0)
    renderer = pyrender.OffscreenRenderer(SIZE, SIZE)
    rendered: list[Image.Image] = []
    try:
        for _, direction, up in VIEWS:
            scene = pyrender.Scene(
                bg_color=np.array([255, 255, 255, 255], dtype=np.uint8),
                ambient_light=np.array([0.45, 0.45, 0.45]),
            )
            scene.add(mesh)
            distance = 2.8
            pose = camera_pose(direction, up, distance)
            scene.add(camera, pose=pose)
            scene.add(
                pyrender.DirectionalLight(color=np.ones(3), intensity=2.0),
                pose=pose,
            )
            pixels, _ = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
            rendered.append(Image.fromarray(pixels[:, :, :3], mode="RGB"))
    finally:
        renderer.delete()
    composite = Image.new("RGB", (SIZE * len(VIEWS), SIZE), "white")
    for index, image in enumerate(rendered):
        composite.paste(image, (index * SIZE, 0))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    composite.save(output_path)


def main() -> None:
    for row in read_manifest():
        mesh_path = Path(row["mesh_path"])
        mesh_path = mesh_path if mesh_path.is_absolute() else ROOT / mesh_path
        image_path = Path(row["image_path"])
        image_path = image_path if image_path.is_absolute() else ROOT / image_path
        render(mesh_path, image_path)
        print(f"{row['object_id']}: {image_path}")


if __name__ == "__main__":
    main()
