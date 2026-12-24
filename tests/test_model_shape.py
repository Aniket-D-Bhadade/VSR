"""Forward-pass shape and sanity check (tests/test_model_shape.py)."""
import sys
from pathlib import Path

import torch

# Make `src` importable when run as `python tests/test_model_shape.py`
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.architecture import build_model  # noqa: E402
from src.utils.config import load_config  # noqa: E402


def test_model_shape() -> None:
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model(cfg).to(device).eval()

    x = torch.randn(2, 1, 75, 46, 140, device=device)
    with torch.inference_mode():
        logits = model(x)

    assert logits.shape == (2, 75, 28), f"Expected (2, 75, 28), got {tuple(logits.shape)}"
    assert torch.isfinite(logits).all(), "Output contains NaN or Inf"

    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Device:           {device}")
    print(f"Input shape:      {tuple(x.shape)}")
    print(f"Output shape:     {tuple(logits.shape)}")
    print(f"Trainable params: {params:,}")
    print("PASS: model shape and finite checks succeeded.")


if __name__ == "__main__":
    test_model_shape()