"""Plot loss, CER, WER, and LR curves from metrics.csv (src/training/plot_logs.py)."""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless-safe for Arch terminal and Colab
import matplotlib.pyplot as plt  # noqa: E402


def read_metrics(csv_path: Path) -> dict[str, list[float]]:
    data: dict[str, list[float]] = {
        "epoch": [],
        "lr": [],
        "train_loss": [],
        "val_loss": [],
        "cer": [],
        "wer": [],
    }
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for key in data:
                data[key].append(float(row[key]))
    return data


def plot_training_curves(csv_path: Path, out_path: Path | None = None) -> Path:
    csv_path = Path(csv_path)
    out_path = Path(out_path) if out_path else csv_path.with_name("curves.png")
    data = read_metrics(csv_path)
    epochs = data["epoch"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # 1. Loss curves
    axes[0].plot(epochs, data["train_loss"], label="Train Loss", marker="o", markersize=3)
    axes[0].plot(epochs, data["val_loss"], label="Val Loss", marker="o", markersize=3)
    axes[0].set_title("CTC Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # 2. Error rates
    axes[1].plot(epochs, data["cer"], label="CER", marker="o", markersize=3)
    axes[1].plot(epochs, data["wer"], label="WER", marker="o", markersize=3)
    axes[1].set_title("Validation Error Rates")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Rate")
    axes[1].set_ylim(0, max(1.05, max(data["wer"], default=1.0) * 1.05))
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    # 3. Learning rate
    axes[2].plot(epochs, data["lr"], label="LR", color="tab:green", marker="o", markersize=3)
    axes[2].set_title("Learning Rate")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("LR")
    axes[2].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot LipNet training metrics.")
    parser.add_argument("path", type=Path, help="Path to metrics.csv or its run directory.")
    parser.add_argument("--out", type=Path, help="Output PNG path.")
    args = parser.parse_args()

    csv_path = args.path / "metrics.csv" if args.path.is_dir() else args.path
    if not csv_path.exists():
        raise FileNotFoundError(f"Could not find {csv_path}")
    saved = plot_training_curves(csv_path, args.out)
    print(f"Saved plot to {saved}")


if __name__ == "__main__":
    main()
