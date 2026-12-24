"""Disk -> PyTorch batches. Goes in src/data/dataset.py."""
import json
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.training.loss import text_to_ids   # 'a'..'z',' ' -> 1..27 (0 = CTC blank)


def normalize_clip(frames):
    """uint8 (T, H, W) -> float tensor (1, T, H, W), mean 0 and std 1.

    Training and inference both call this, so their inputs match.
    """
    # ascontiguousarray: a flipped array has negative strides, which torch rejects
    x = torch.from_numpy(np.ascontiguousarray(frames)).float()    # (75, 46, 140)
    x = (x - x.mean()) / (x.std() + 1e-6)       # removes lighting/contrast differences
    return x.unsqueeze(0)                       # add channel axis: (1, 75, 46, 140)


def split_manifest(cfg):
    """Return {'train': [...], 'val': [...], 'test': [...]} from manifest.json."""
    d = cfg["data"]
    items = json.loads(cfg["paths"]["manifest"].read_text())      # list of dicts
    items = [x for x in items if x["speaker"] in d["speakers"]]

    if d["split_mode"] == "speaker":            # test on people never seen in training
        held_out = set(d["val_speakers"]) | set(d["test_speakers"])
        splits = {
            "train": [x for x in items if x["speaker"] not in held_out],
            "val": [x for x in items if x["speaker"] in d["val_speakers"]],
            "test": [x for x in items if x["speaker"] in d["test_speakers"]],
        }
    elif d["split_mode"] == "random":           # new sentences, known speakers
        # A private, seeded generator: the same shuffle on every run
        random.Random(cfg["train"]["seed"]).shuffle(items)
        n_val = max(1, int(len(items) * d["val_fraction"]))
        n_test = max(1, int(len(items) * d["test_fraction"]))
        splits = {
            "val": items[:n_val],
            "test": items[n_val:n_val + n_test],
            "train": items[n_val + n_test:],
        }
    else:
        raise ValueError(f"Unknown split_mode: {d['split_mode']!r}")

    for name, part in splits.items():
        if not part:
            raise ValueError(f"'{name}' split is empty: check data settings in config.yaml")
    return splits


class LipDataset(Dataset):
    """One item = (video tensor, label ids)."""

    def __init__(self, items, cfg, augment=False):
        self.items = items
        self.cfg = cfg
        self.augment = augment                  # True only for training

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        item = self.items[i]
        frames = np.load(self.cfg["paths"]["processed_dir"] / item["file"])   # (75, 46, 140)

        # Mirror left-right (last axis is width). The spoken words don't change.
        if self.augment and random.random() < self.cfg["data"]["flip_prob"]:
            frames = frames[:, :, ::-1]

        x = normalize_clip(frames)                                  # (1, 75, 46, 140)
        ids = text_to_ids(item["text"], self.cfg["vocab"]["characters"])
        y = torch.tensor(ids, dtype=torch.long)                     # (L,)
        return x, y


def collate_fn(batch):
    """Combine B items into one batch."""
    xs, ys = zip(*batch)                        # [(x, y), ...] -> (x, ...), (y, ...)
    x = torch.stack(xs)                                             # (B, 1, 75, 46, 140)
    targets = torch.cat(ys)                                         # (L1 + L2 + ... + LB,)
    input_lengths = torch.full((len(xs),), x.shape[2], dtype=torch.long)    # [75, 75, ...]
    target_lengths = torch.tensor([len(y) for y in ys], dtype=torch.long)   # [L1, L2, ...]
    return x, targets, input_lengths, target_lengths


def make_loader(items, cfg, train=False):
    """Shuffle and augment only when train=True."""
    t = cfg["train"]
    return DataLoader(
        LipDataset(items, cfg, augment=train),
        batch_size=t["batch_size"],
        shuffle=train,
        num_workers=t["num_workers"],           # background processes that load clips
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),   # faster CPU -> GPU copies
    )