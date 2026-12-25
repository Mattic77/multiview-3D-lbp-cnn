"""Evaluate global LBP with seven 1-nearest-neighbour distance metrics."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.dataset import ROOT, load_composite, read_manifest
from common.lbp import METRICS, descriptor, distance


def main() -> None:
    rows = read_manifest()
    train = [row for row in rows if row["split"] == "train"]
    test = [row for row in rows if row["split"] == "test"]
    if not train or not test:
        raise ValueError("The manifest must contain both train and test objects.")
    train_features = [descriptor(load_composite(row)) for row in train]
    test_features = [descriptor(load_composite(row)) for row in test]
    results = []
    for metric in METRICS:
        predictions = []
        for feature in test_features:
            nearest = min(
                range(len(train)),
                key=lambda index: distance(feature, train_features[index], metric),
            )
            predictions.append(train[nearest]["category"])
        accuracy = accuracy_score(
            [row["category"] for row in test], predictions
        )
        results.append({"metric": metric, "accuracy": accuracy})
        print(f"{metric:16s} {accuracy:.2%}")

    output = ROOT / "01-objets3d-lbp" / "resultats" / "metriques.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("metric", "accuracy"))
        writer.writeheader()
        writer.writerows(results)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
