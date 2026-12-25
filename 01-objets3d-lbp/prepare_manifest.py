"""Create a deterministic stratified train/test manifest from curated mesh folders."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
SUPPORTED = {".obj", ".ply", ".stl", ".glb", ".gltf", ".dae", ".off"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=ROOT / "data" / "models")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "manifest.csv")
    parser.add_argument("--test-size", type=int, default=34)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    categories = sorted(path for path in args.models.iterdir() if path.is_dir()) \
        if args.models.is_dir() else []
    objects = [
        (category.name, mesh)
        for category in categories
        for mesh in sorted(category.rglob("*"))
        if mesh.is_file() and mesh.suffix.lower() in SUPPORTED
    ]
    if len({category for category, _ in objects}) < 2:
        parser.error(f"Place meshes in at least two category folders under {args.models}")
    if args.test_size < len({category for category, _ in objects}):
        parser.error("--test-size must be at least the number of categories")
    identifiers = [f"{category}__{mesh.stem}" for category, mesh in objects]
    if len(set(identifiers)) != len(identifiers):
        parser.error("Mesh filenames must be unique within each category.")

    indices = list(range(len(objects)))
    labels = [category for category, _ in objects]
    try:
        train_indices, test_indices = train_test_split(
            indices,
            test_size=args.test_size,
            random_state=args.seed,
            stratify=labels,
        )
    except ValueError as error:
        parser.error(f"Cannot create stratified split: {error}")
    split_by_index = {index: "train" for index in train_indices}
    split_by_index.update({index: "test" for index in test_indices})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("object_id", "category", "split", "mesh_path", "image_path"),
        )
        writer.writeheader()
        for index, (category, mesh) in enumerate(objects):
            try:
                mesh_reference = mesh.relative_to(ROOT).as_posix()
            except ValueError:
                mesh_reference = str(mesh.resolve())
            object_id = identifiers[index]
            writer.writerow({
                "object_id": object_id,
                "category": category,
                "split": split_by_index[index],
                "mesh_path": mesh_reference,
                "image_path": f"data/images/{object_id}.png",
            })
    print(
        f"Manifest: {len(objects)} objects, "
        f"{len(train_indices)} train / {len(test_indices)} test, "
        f"{len(set(labels))} categories -> {args.output}"
    )


if __name__ == "__main__":
    main()
