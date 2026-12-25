"""Training loop for the LipNet CTC model (src/training/train.py)."""
import argparse
import csv
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path, PurePath

import numpy as np
import torch
import torch.nn as nn

# Make `src` importable when run as `python src/training/train.py`
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.dataset import make_loader, split_manifest  # noqa: E402
from src.models.architecture import build_model  # noqa: E402
from src.training.loss import build_ctc_loss, greedy_decode, ids_to_text  # noqa: E402
from src.utils.config import load_config  # noqa: E402

METRICS_FIELDS = [
    "epoch",
    "lr",
    "train_loss",
    "val_loss",
    "cer",
    "wer",
    "best_cer",
    "epoch_time_sec",
    "peak_vram_mb",
    "is_best",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def levenshtein(a, b) -> int:
    """Edit distance between two sequences (strings or word lists)."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, start=1):
        curr = [i]
        for j, y in enumerate(b, start=1):
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + (x != y)))
        prev = curr
    return prev[-1]


def unpack_targets(targets: torch.Tensor, lengths: torch.Tensor, chars: str) -> list[str]:
    """Split 1D concatenated CTC targets back into ground-truth strings."""
    return [ids_to_text(t, chars) for t in targets.split(lengths.tolist())]


def forward_loss(model, criterion, batch, device):
    """Run one batch. Returns (logits, loss, targets, target_lengths)."""
    x, targets, in_len, tgt_len = batch
    x = x.to(device, non_blocking=True)

    with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
        logits = model(x)  # (B, T, C)

    log_probs = logits.float().log_softmax(dim=-1).transpose(0, 1)  # (T, B, C)
    loss = criterion(log_probs, targets.to(device, non_blocking=True), in_len, tgt_len)
    return logits, loss, targets, tgt_len


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, accum: int) -> float:
    model.train()
    num_batches = len(loader)
    total_loss = torch.zeros((), device=device)
    optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(loader):
        _, loss, _, _ = forward_loss(model, criterion, batch, device)

        group = min(accum, num_batches - step // accum * accum)
        scaler.scale(loss / group).backward()
        total_loss += loss.detach()

        if (step + 1) % accum == 0 or step + 1 == num_batches:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

    return total_loss.item() / num_batches


@torch.inference_mode()
def evaluate(model, loader, criterion, device, chars: str, num_samples: int = 8):
    model.eval()
    total_loss, total_items = 0.0, 0
    char_edits = char_total = word_edits = word_total = 0
    samples: list[dict] = []

    for batch in loader:
        logits, loss, targets, tgt_len = forward_loss(model, criterion, batch, device)
        batch_size = logits.size(0)
        total_loss += loss.item() * batch_size
        total_items += batch_size

        preds = greedy_decode(logits.float().cpu(), chars)
        refs = unpack_targets(targets, tgt_len, chars)

        for pred, ref in zip(preds, refs):
            ref_words = ref.split()
            c_ed = levenshtein(pred, ref)
            w_ed = levenshtein(pred.split(), ref_words)
            char_edits += c_ed
            char_total += len(ref)
            word_edits += w_ed
            word_total += len(ref_words)

            if len(samples) < num_samples:
                samples.append(
                    {
                        "ref": ref,
                        "pred": pred,
                        "char_edits": c_ed,
                        "word_edits": w_ed,
                    }
                )

    return (
        total_loss / total_items,
        char_edits / max(1, char_total),
        word_edits / max(1, word_total),
        samples,
    )


def to_plain(obj):
    """Turn Path objects into strings so checkpoints load with weights_only=True."""
    if isinstance(obj, dict):
        return {k: to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_plain(v) for v in obj]
    return str(obj) if isinstance(obj, PurePath) else obj


def save_checkpoint(state: dict, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def append_metrics_csv(csv_path: Path, row: dict) -> None:
    file_exists = csv_path.exists() and csv_path.stat().st_size > 0
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=METRICS_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def append_predictions_jsonl(jsonl_path: Path, epoch: int, samples: list[dict]) -> None:
    record = {"epoch": epoch, "samples": samples}
    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LipNet CTC model.")
    parser.add_argument("--epochs", type=int, help="Total epochs (overrides config).")
    parser.add_argument("--lr", type=float, help="Learning rate (overrides config).")
    parser.add_argument("--accum", type=int, help="Batches per optimizer step.")
    parser.add_argument("--resume", type=Path, help="Checkpoint to continue from.")
    parser.add_argument("--run-name", type=str, help="Folder name under outputs/logs/.")
    parser.add_argument("--num-samples", type=int, default=8, help="Val predictions logged/epoch.")
    parser.add_argument("--no-plot", action="store_true", help="Skip saving curves.png each epoch.")
    args = parser.parse_args()

    cfg = load_config()
    train_cfg = cfg["train"]
    chars = cfg["vocab"]["characters"]

    epochs = args.epochs if args.epochs is not None else train_cfg.get("epochs", 20)
    lr = float(args.lr if args.lr is not None else train_cfg.get("lr", 1e-4))
    accum = args.accum if args.accum is not None else train_cfg.get("accum_steps", 1)
    if accum < 1:
        parser.error("--accum must be at least 1")

    set_seed(train_cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    torch.backends.cudnn.benchmark = use_cuda

    splits = split_manifest(cfg)
    train_loader = make_loader(splits["train"], cfg, train=True)
    val_loader = make_loader(splits["val"], cfg, train=False)
    if len(train_loader) == 0 or len(val_loader) == 0:
        raise RuntimeError("Train or val loader is empty. Check the manifest and batch size.")

    model = build_model(cfg).to(device)
    criterion = build_ctc_loss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=1e-4, fused=use_cuda
    )
    scaler = torch.amp.GradScaler(device.type, enabled=use_cuda)

    ckpt_dir = Path(cfg.get("paths", {}).get("models_dir", "models"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path, last_path = ckpt_dir / "best.pt", ckpt_dir / "last.pt"

    start_epoch = 1
    best = (float("inf"), float("inf"))
    run_name = args.run_name

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if ckpt.get("scaler_state_dict"):
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best = tuple(ckpt.get("best", (ckpt["cer"], ckpt["val_loss"])))
        if not run_name:
            run_name = ckpt.get("run_name")
        if args.lr is not None:
            for group in optimizer.param_groups:
                group["lr"] = lr

    if not run_name:
        run_name = datetime.now().strftime("run_%Y%m%d_%H%M%S")

    log_dir = Path(cfg.get("paths", {}).get("outputs_dir", "outputs")) / "logs" / run_name
    log_dir.mkdir(parents=True, exist_ok=True)
    metrics_csv = log_dir / "metrics.csv"
    preds_jsonl = log_dir / "predictions.jsonl"

    plot_fn = None
    if not args.no_plot:
        try:
            from src.training.plot_logs import plot_training_curves

            plot_fn = plot_training_curves
        except ImportError:
            plot_fn = None

    print(f"Device: {device} | Train: {len(splits['train'])} | Val: {len(splits['val'])}")
    print(f"Epochs: {start_epoch}-{epochs} | LR: {optimizer.param_groups[0]['lr']} | Accum: {accum}")
    print(f"Checkpoints: {ckpt_dir}")
    print(f"Logs:        {log_dir}\n")

    for epoch in range(start_epoch, epochs + 1):
        if use_cuda:
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()

        tr_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, accum
        )
        val_loss, cer, wer, samples = evaluate(
            model, val_loader, criterion, device, chars, num_samples=args.num_samples
        )

        if use_cuda:
            torch.cuda.synchronize(device)
            peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        else:
            peak_vram_mb = 0.0
        elapsed = time.perf_counter() - t0
        current_lr = optimizer.param_groups[0]["lr"]

        improved = (cer, val_loss) < best
        if improved:
            best = (cer, val_loss)

        append_metrics_csv(
            metrics_csv,
            {
                "epoch": epoch,
                "lr": f"{current_lr:.8g}",
                "train_loss": f"{tr_loss:.6f}",
                "val_loss": f"{val_loss:.6f}",
                "cer": f"{cer:.6f}",
                "wer": f"{wer:.6f}",
                "best_cer": f"{best[0]:.6f}",
                "epoch_time_sec": f"{elapsed:.2f}",
                "peak_vram_mb": f"{peak_vram_mb:.1f}",
                "is_best": int(improved),
            },
        )
        append_predictions_jsonl(preds_jsonl, epoch, samples)

        if plot_fn is not None:
            plot_fn(metrics_csv, log_dir / "curves.png")

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | train_loss={tr_loss:.4f} | "
            f"val_loss={val_loss:.4f} | CER={cer:.3f} | WER={wer:.3f} | "
            f"lr={current_lr:.2e} | time={elapsed:.1f}s | vram={peak_vram_mb:.0f}MB"
        )
        if samples:
            print(f"  ref : {samples[0]['ref']!r}\n  pred: {samples[0]['pred']!r}")

        state = {
            "epoch": epoch,
            "run_name": run_name,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "val_loss": val_loss,
            "cer": cer,
            "wer": wer,
            "best": list(best),
            "config": to_plain(cfg),
        }
        save_checkpoint(state, last_path)
        if improved:
            save_checkpoint(state, best_path)
            print(f"  -> New best (CER={cer:.3f}, val_loss={val_loss:.4f})")


if __name__ == "__main__":
    main()
