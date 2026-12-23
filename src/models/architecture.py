"""LipNet-style network: 3D-CNN -> bidirectional RNN -> per-frame character scores."""
import torch.nn as nn


def conv_block(c_in, c_out, kernel, stride, padding, dropout):
    return nn.Sequential(
        nn.Conv3d(c_in, c_out, kernel, stride, padding),   # learns shape + motion
        nn.BatchNorm3d(c_out),                             # keeps activations well scaled
        nn.ReLU(inplace=True),
        nn.MaxPool3d((1, 2, 2)),                           # halve H and W, keep time
        nn.Dropout3d(dropout),
    )


class LipNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        m, v = cfg["model"], cfg["video"]
        c1, c2, c3 = m["conv_channels"]
        p = m["dropout"]
        # Tuples are (time, height, width). Shapes shown for a 46x140 input.
        self.cnn = nn.Sequential(
            conv_block(1, c1, (3, 5, 5), (1, 2, 2), (1, 2, 2), p),   # -> (32, 75, 11, 35)
            conv_block(c1, c2, (3, 5, 5), 1, (1, 2, 2), p),          # -> (64, 75,  5, 17)
            conv_block(c2, c3, (3, 3, 3), 1, 1, p),                  # -> (96, 75,  2,  8)
        )
        # Work out the CNN output size, so changing crop size in config still works
        h, w = (v["crop_height"] + 1) // 2, (v["crop_width"] + 1) // 2   # stride-2 conv
        for _ in range(3):                                              # three poolings
            h, w = h // 2, w // 2
        rnn_cls = {"gru": nn.GRU, "lstm": nn.LSTM}[m["rnn_type"]]
        self.rnn = rnn_cls(c3 * h * w, m["rnn_hidden"], m["rnn_layers"],
                           batch_first=True, bidirectional=True,
                           dropout=p if m["rnn_layers"] > 1 else 0.0)
        self.dropout = nn.Dropout(p)
        self.classifier = nn.Linear(2 * m["rnn_hidden"], cfg["vocab"]["num_classes"])

    def forward(self, x):                        # (B, 1, 75, 46, 140)
        x = self.cnn(x)                          # (B, 96, 75, 2, 8)
        x = x.permute(0, 2, 1, 3, 4)             # (B, 75, 96, 2, 8)  time comes second
        x = x.flatten(start_dim=2)               # (B, 75, 1536)      one vector per frame
        x, _ = self.rnn(x)                       # (B, 75, 512)       forward + backward
        return self.classifier(self.dropout(x))  # (B, 75, 28)        raw scores (logits)