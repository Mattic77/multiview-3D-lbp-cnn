"""Train a small CNN from scratch over multiple random seeds."""

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import accuracy_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.dataset import ROOT, image_path, read_manifest


class CompositeDataset(Dataset):
    def __init__(self, rows: list[dict[str, str]], labels: dict[str, int]):
        self.rows = rows
        self.labels = labels

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.rows[index]
        image = Image.open(image_path(row)).convert("RGB")
        pixels = np.asarray(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(pixels).permute(2, 0, 1)
        return tensor, self.labels[row["category"]]


class SmallCNN(nn.Module):
    def __init__(self, classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.35),
            nn.Linear(64 * 4 * 4, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, classes),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(image))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    args = parser.parse_args()

    rows = read_manifest()
    train = [row for row in rows if row["split"] == "train"]
    test = [row for row in rows if row["split"] == "test"]
    categories = sorted({row["category"] for row in rows})
    if not train or not test or len(categories) < 2:
        raise ValueError("Need train and test objects from at least two categories.")
    labels = {category: index for index, category in enumerate(categories)}
    train_data = CompositeDataset(train, labels)
    test_data = CompositeDataset(test, labels)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results: list[dict[str, int | float]] = []
    loss_curves: list[list[float]] = []

    for seed in args.seeds:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        loader = DataLoader(
            train_data,
            batch_size=args.batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
        )
        model = SmallCNN(len(categories)).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
        loss_function = nn.CrossEntropyLoss()
        model.train()
        epoch_losses: list[float] = []
        for _ in range(args.epochs):
            total_loss = 0.0
            batches = 0
            for images, targets in loader:
                images, targets = images.to(device), targets.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = loss_function(model(images), targets)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.detach().cpu())
                batches += 1
            epoch_losses.append(total_loss / batches)
        loss_curves.append(epoch_losses)

        model.eval()
        predictions: list[int] = []
        expected: list[int] = []
        with torch.no_grad():
            for images, targets in DataLoader(test_data, batch_size=args.batch_size):
                predictions.extend(model(images.to(device)).argmax(1).cpu().tolist())
                expected.extend(targets.tolist())
        accuracy = accuracy_score(expected, predictions)
        results.append({"seed": seed, "accuracy": float(accuracy)})
        print(f"seed={seed:2d} accuracy={accuracy:.2%} ({device})")

    output = ROOT / "03-objets3d-cnn" / "resultats" / "benchmark.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("seed", "accuracy"))
        writer.writeheader()
        writer.writerows(results)
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.plot(range(1, args.epochs + 1), np.mean(loss_curves, axis=0))
    axis.set_xlabel("Epoque")
    axis.set_ylabel("Perte d'entrainement")
    axis.set_title("Courbes d'entrainement du CNN")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output.parent / "courbes-entrainement.png", dpi=160)
    plt.close(figure)

    lbp_path = ROOT / "01-objets3d-lbp" / "resultats" / "metriques.csv"
    comparison_path = (
        ROOT / "02-objets3d-lbp-multiechelle" / "resultats" / "comparaison.csv"
    )
    baselines = []
    if lbp_path.exists():
        with lbp_path.open(newline="", encoding="utf-8") as stream:
            baselines.extend(
                (f"LBP global ({row['metric']})", float(row["accuracy"]))
                for row in csv.DictReader(stream)
                if row["metric"] in {"l1", "chi2"}
            )
    if comparison_path.exists():
        with comparison_path.open(newline="", encoding="utf-8") as stream:
            baselines.extend(
                (f"LBP {row['mode']} ({row['color']})", float(row["accuracy"]))
                for row in csv.DictReader(stream)
                if (row["mode"], row["color"]) == ("pyramid", "gray")
            )
    figure, axis = plt.subplots(figsize=(8, 4))
    names = [name for name, _ in baselines] + ["CNN (moyenne)"]
    plot_scores = [score for _, score in baselines] + [float(np.mean(cnn_scores))]
    axis.bar(names, plot_scores, color=["#8aa6c1"] * len(baselines) + ["#d17b49"])
    axis.set_ylim(0, 1)
    axis.set_ylabel("Exactitude")
    axis.set_title("CNN face aux reperes LBP")
    axis.tick_params(axis="x", rotation=15)
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output.parent / "benchmark-cnn.png", dpi=160)
    plt.close(figure)
    cnn_scores = [float(row["accuracy"]) for row in results]
    print(
        f"Mean={np.mean(cnn_scores):.2%}, std={np.std(cnn_scores):.2%}, "
        f"min={min(cnn_scores):.2%}, max={max(cnn_scores):.2%}; saved {output}"
    )


if __name__ == "__main__":
    main()
