"""Compare LBP spatial scales, radii and color representations."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.dataset import ROOT, load_composite, read_manifest
from common.lbp import descriptor, distance


CONFIGURATIONS = (
    ("global", "gray"),
    ("grid2", "gray"),
    ("grid3", "gray"),
    ("grid4", "gray"),
    ("pyramid", "gray"),
    ("multi-radius", "gray"),
    ("pyramid", "mosaic"),
    ("pyramid", "per-channel"),
)


def main() -> None:
    rows = read_manifest()
    train = [row for row in rows if row["split"] == "train"]
    test = [row for row in rows if row["split"] == "test"]
    if not train or not test:
        raise ValueError("The manifest must contain both train and test objects.")
    train_images = [load_composite(row) for row in train]
    test_images = [load_composite(row) for row in test]
    results: list[dict[str, str | float]] = []
    pyramid_predictions: list[str] | None = None
    for mode, color in CONFIGURATIONS:
        train_features = [descriptor(image, mode, color=color) for image in train_images]
        test_features = [descriptor(image, mode, color=color) for image in test_images]
        predictions = []
        for feature in test_features:
            nearest = min(
                range(len(train)),
                key=lambda index: distance(feature, train_features[index], "chi2"),
            )
            predictions.append(train[nearest]["category"])
        accuracy = accuracy_score(
            [row["category"] for row in test], predictions
        )
        results.append({
            "mode": mode,
            "color": color,
            "metric": "chi2",
            "accuracy": accuracy,
        })
        print(f"{mode:14s} {color:12s} {accuracy:.2%}")
        if (mode, color) == ("pyramid", "gray"):
            pyramid_predictions = predictions

    output = ROOT / "02-objets3d-lbp-multiechelle" / "resultats" / "comparaison.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=("mode", "color", "metric", "accuracy")
        )
        writer.writeheader()
        writer.writerows(results)
    output.parent.mkdir(parents=True, exist_ok=True)
    labels = sorted({row["category"] for row in rows})
    true_labels = [row["category"] for row in test]
    matrix = confusion_matrix(true_labels, pyramid_predictions, labels=labels)
    figure, axis = plt.subplots(figsize=(8, 6))
    ConfusionMatrixDisplay(matrix, display_labels=labels).plot(
        ax=axis, cmap="Blues", colorbar=False, values_format="d"
    )
    axis.set_title("Matrice de confusion - LBP pyramidal, gris")
    figure.tight_layout()
    figure.savefig(output.parent / "confusion-gris_pyramide.png", dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(11, 5))
    names = [f"{item['mode']}\n{item['color']}" for item in results]
    scores = [float(item["accuracy"]) for item in results]
    axis.bar(names, scores, color="#4776a8")
    axis.set_ylim(0, 1)
    axis.set_ylabel("Exactitude")
    axis.set_title("Comparaison des modes LBP")
    axis.grid(axis="y", alpha=0.25)
    for index, score in enumerate(scores):
        axis.text(index, score + 0.015, f"{score:.1%}", ha="center", fontsize=8)
    figure.tight_layout()
    figure.savefig(output.parent / "comparaison-modes.png", dpi=160)
    plt.close(figure)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
