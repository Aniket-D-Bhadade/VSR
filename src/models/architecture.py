"""LipNet-style 3D-CNN + BiGRU model (src/models/architecture.py)."""
import torch
import torch.nn as nn


def _conv_block(
    in_ch: int,
    out_ch: int,
    kernel: tuple[int, int, int],
    stride: tuple[int, int, int],
    padding: tuple[int, int, int],
    dropout: float,
) -> nn.Sequential:
    """Conv3d -> BatchNorm -> ReLU -> spatial-only pool -> channel dropout."""
    return nn.Sequential(
        # BatchNorm has its own bias, so the convolution does not need one
        nn.Conv3d(in_ch, out_ch, kernel, stride, padding, bias=False),
        nn.BatchNorm3d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool3d(kernel_size=(1, 2, 2)),
        nn.Dropout3d(dropout),
    )


class LipNet(nn.Module):
    """Maps lip clips (B, 1, T, H, W) to per-frame logits (B, T, num_classes).

    No layer changes the time dimension, so T in equals T out.
    """

    def __init__(
        self,
        num_classes: int = 28,
        hidden_size: int = 256,
        dropout: float = 0.3,
        cnn_channels: tuple[int, int, int] = (32, 64, 96),
        img_size: tuple[int, int] = (46, 140),
    ):
        super().__init__()
        c1, c2, c3 = cnn_channels

        self.conv = nn.Sequential(
            _conv_block(1, c1, (3, 5, 5), (1, 2, 2), (1, 2, 2), dropout),
            _conv_block(c1, c2, (3, 5, 5), (1, 1, 1), (1, 2, 2), dropout),
            _conv_block(c2, c3, (3, 3, 3), (1, 1, 1), (1, 1, 1), dropout),
        )

        # Per-frame feature size. Only block 1 strides; each block then halves H and W.
        h, w = img_size
        h, w = (h + 1) // 2, (w + 1) // 2
        for _ in range(3):
            h, w = h // 2, w // 2
        if h < 1 or w < 1:
            raise ValueError(f"img_size {img_size} is too small for this network")

        self.gru = nn.GRU(
            input_size=c3 * h * w,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,  # applied between the two GRU layers
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)                   # (B, C, T, H', W')
        x = x.transpose(1, 2).flatten(2)   # (B, T, C * H' * W')
        x, _ = self.gru(x)                 # (B, T, 2 * hidden)
        return self.fc(self.dropout(x))    # (B, T, num_classes)


def build_model(cfg: dict) -> LipNet:
    """Instantiate LipNet from the loaded config.yaml dictionary."""
    model_cfg = cfg.get("model", {})
    data_cfg = cfg.get("data", {})

    return LipNet(
        num_classes=len(cfg["vocab"]["characters"]) + 1,  # +1 for CTC blank
        hidden_size=model_cfg.get("hidden_size", 256),
        dropout=model_cfg.get("dropout", 0.3),
        cnn_channels=tuple(model_cfg.get("cnn_channels", (32, 64, 96))),
        img_size=(data_cfg.get("img_height", 46), data_cfg.get("img_width", 140)),
    )