from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-ai-hw2")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/ai-hw2-cache")

import matplotlib.pyplot as plt

from src.utils import ensure_dir


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        print(f"Skipping missing file: {path}")
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def plot_line(rows: list[dict[str, str]], x_key: str, y_key: str, title: str, ylabel: str, output: Path) -> None:
    if not rows:
        return
    xs = [int(float(row[x_key])) for row in rows]
    ys = [float(row[y_key]) for row in rows]
    plt.figure(figsize=(7, 4.5))
    plt.plot(xs, ys, marker="o", linewidth=1.8)
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output, dpi=160)
    plt.close()
    print(f"Wrote {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create report-ready plots from result CSVs.")
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    plot_dir = ensure_dir(results_dir / "plots")

    plot_line(read_csv(results_dir / "simclr_loss.csv"), "epoch", "loss", "SimCLR Training Loss", "NT-Xent loss", plot_dir / "simclr_loss.png")
    plot_line(read_csv(results_dir / "simclr_knn.csv"), "epoch", "knn_accuracy", "SimCLR kNN Monitor", "Accuracy", plot_dir / "simclr_knn.png")
    plot_line(read_csv(results_dir / "linear_probe.csv"), "epoch", "test_accuracy", "Linear Probe Accuracy", "Accuracy", plot_dir / "linear_probe_accuracy.png")
    plot_line(read_csv(results_dir / "supervised.csv"), "epoch", "test_accuracy", "Supervised Baseline Accuracy", "Accuracy", plot_dir / "supervised_accuracy.png")


if __name__ == "__main__":
    main()
