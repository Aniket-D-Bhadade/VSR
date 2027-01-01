"""
Evaluate a trained SilentSense checkpoint on held-out speakers (default: test split).

Usage:
  python -m src.training.evaluate --checkpoint models/best.pt --split test
  python -m src.training.evaluate --checkpoint models/best.pt --split val
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path

import torch

from src.data.dataset import make_loader, split_manifest
from src.models.architecture import build_model
from src.training.loss import build_ctc_loss, greedy_decode
from src.training.train import levenshtein, unpack_targets
from src.utils.config import load_config

FALLBACK_CHARS = "abcdefghijklmnopqrstuvwxyz "


def extract_chars(cfg) -> str:
    """Finds the character vocabulary in config, matching live_cam.py behavior."""
    candidates = [
        ("data", "characters"),
        ("data", "chars"),
        ("data", "alphabet"),
        ("model", "characters"),
        ("vocab", "characters"),
        ("characters",),
        ("chars",),
        ("alphabet",),
    ]
    for path in candidates:
        cur = cfg
        for key in path:
            if isinstance(cur, Mapping) and key in cur:
                cur = cur[key]
            elif hasattr(cur, key):
                cur = getattr(cur, key)
            else:
                cur = None
                break
        if isinstance(cur, str) and len(cur) > 0:
            return cur

    print(f"[WARN] 'characters' not found in config; falling back to {FALLBACK_CHARS!r}")
    return FALLBACK_CHARS


def load_checkpoint(
    model: torch.nn.Module, ckpt_path: Path, device: torch.device
) -> dict:
    """Loads weights safely (weights_only=True) and returns any saved metadata."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    meta: dict = {}
    if isinstance(ckpt, Mapping):
        state_dict = ckpt
        for key in ("model_state_dict", "model", "state_dict"):
            if key in ckpt:
                state_dict = ckpt[key]
                break
        for key in ("epoch", "best_cer", "cer", "best_wer", "wer", "val_loss", "best_loss"):
            if key in ckpt:
                meta[key] = ckpt[key]
    else:
        state_dict = ckpt

    model.load_state_dict(state_dict)
    model.eval()
    return meta


def _first_present(mapping: Mapping, keys: tuple[str, ...]):
    for k in keys:
        if k in mapping and mapping[k] is not None:
            return mapping[k]
    return None


def parse_batch(
    batch,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """
    Extracts (videos, targets, input_lengths, target_lengths) from dict or tuple batches.
    Raises a descriptive error instead of guessing if a format looks ambiguous.
    """
    if isinstance(batch, Mapping):
        videos = _first_present(batch, ("videos", "video", "x", "frames", "inputs"))
        targets = _first_present(batch, ("targets", "target", "y", "labels"))
        input_lengths = _first_present(
            batch, ("input_lengths", "input_len", "video_lengths", "video_len", "lengths_x")
        )
        target_lengths = _first_present(
            batch, ("target_lengths", "target_len", "label_lengths", "lengths_y", "lengths")
        )
        if videos is None or targets is None or target_lengths is None:
            raise ValueError(f"Unrecognized dict batch keys: {list(batch.keys())}")
        return videos, targets, input_lengths, target_lengths

    if isinstance(batch, (tuple, list)):
        videos = None
        int_tensors: list[torch.Tensor] = []
        for item in batch:
            if isinstance(item, torch.Tensor):
                if item.ndim == 5 and videos is None:
                    videos = item
                elif item.dtype in (torch.int64, torch.int32, torch.int16, torch.uint8):
                    int_tensors.append(item)

        if videos is None:
            desc = [(type(x).__name__, tuple(x.shape) if isinstance(x, torch.Tensor) else None) for x in batch]
            raise ValueError(f"Could not find 5D video tensor in batch: {desc}")

        batch_size = videos.shape[0]
        if len(int_tensors) == 2:
            a, b = int_tensors
            if a.ndim == 1 and a.shape[0] == batch_size and int(a.sum().item()) == b.numel():
                return videos, b, None, a
            if b.ndim == 1 and b.shape[0] == batch_size and int(b.sum().item()) == a.numel():
                return videos, a, None, b
            if a.ndim == 2 and b.ndim == 1 and b.shape[0] == batch_size:
                return videos, a, None, b
            if b.ndim == 2 and a.ndim == 1 and a.shape[0] == batch_size:
                return videos, b, None, a
            raise ValueError(
                f"Ambiguous 2-tensor batch targets/lengths: {[tuple(t.shape) for t in int_tensors]}"
            )

        if len(int_tensors) == 3:
            targets_candidates = [
                t for t in int_tensors if t.ndim == 2 or t.shape[0] != batch_size
            ]
            if len(targets_candidates) != 1:
                raise ValueError(
                    f"Ambiguous 3-tensor batch layout: {[tuple(t.shape) for t in int_tensors]}"
                )
            targets = targets_candidates[0]
            lengths_pair = [t for t in int_tensors if t is not targets]
            l1, l2 = lengths_pair
            if l1.float().mean().item() > l2.float().mean().item():
                input_lengths, target_lengths = l1, l2
            elif l2.float().mean().item() > l1.float().mean().item():
                input_lengths, target_lengths = l2, l1
            else:
                raise ValueError(
                    f"Cannot distinguish input_lengths vs target_lengths: "
                    f"{l1.tolist()[:4]} vs {l2.tolist()[:4]}"
                )
            if targets.ndim == 1 and int(target_lengths.sum().item()) != targets.shape[0]:
                raise ValueError(
                    f"target_lengths sum ({int(target_lengths.sum().item())}) != "
                    f"len(targets) ({targets.shape[0]})"
                )
            return videos, targets, input_lengths, target_lengths

        desc = [(type(x).__name__, tuple(x.shape) if isinstance(x, torch.Tensor) else None) for x in batch]
        raise ValueError(f"Unsupported tuple batch layout: {desc}")

    raise ValueError(f"Unsupported batch type: {type(batch).__name__}")


@torch.no_grad()
def evaluate_speaker(
    speaker: str,
    model: torch.nn.Module,
    loader,
    criterion: torch.nn.Module,
    device: torch.device,
    chars: str,
) -> tuple[dict, list[dict]]:
    total_loss = 0.0
    total_clips = 0
    total_char_edits = 0
    total_chars = 0
    total_word_edits = 0
    total_words = 0
    total_exact = 0
    records: list[dict] = []

    t_start = time.perf_counter()
    for batch in loader:
        videos, targets, input_lengths, target_lengths = parse_batch(batch)
        batch_size = videos.shape[0]
        videos = videos.to(device, non_blocking=True)

        # Run forward pass in AMP on CUDA, then cast logits back to float32 for CTC loss
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            logits = model(videos)

        if logits.shape[0] == batch_size:
            t_steps = logits.shape[1]
            log_probs = logits.float().log_softmax(dim=-1).transpose(0, 1)
        elif logits.shape[1] == batch_size:
            t_steps = logits.shape[0]
            log_probs = logits.float().log_softmax(dim=-1)
        else:
            raise ValueError(
                f"Unexpected logits shape {tuple(logits.shape)} for batch_size={batch_size}"
            )

        if input_lengths is None:
            input_lengths_cpu = torch.full((batch_size,), t_steps, dtype=torch.long)
        else:
            input_lengths_cpu = input_lengths.detach().to("cpu", dtype=torch.long)
        target_lengths_cpu = target_lengths.detach().to("cpu", dtype=torch.long)
        targets_cpu = targets.detach().to("cpu", dtype=torch.long)

        loss = criterion(
            log_probs,
            targets_cpu.to(device, non_blocking=True),
            input_lengths_cpu,
            target_lengths_cpu,
        )

        refs = unpack_targets(targets_cpu, target_lengths_cpu, chars)
        preds = greedy_decode(logits, chars)
        if len(refs) != batch_size or len(preds) != batch_size:
            raise ValueError(
                f"Decoded count mismatch: refs={len(refs)}, preds={len(preds)}, batch={batch_size}"
            )

        total_loss += float(loss.item()) * batch_size
        total_clips += batch_size

        for ref, pred in zip(refs, preds):
            ref_clean = ref.strip()
            pred_clean = pred.strip()
            c_edits = levenshtein(list(ref_clean), list(pred_clean))
            w_edits = levenshtein(ref_clean.split(), pred_clean.split())
            exact = pred_clean == ref_clean

            total_char_edits += c_edits
            total_chars += len(ref_clean)
            total_word_edits += w_edits
            total_words += len(ref_clean.split())
            total_exact += int(exact)

            records.append(
                {
                    "speaker": speaker,
                    "ref": ref_clean,
                    "pred": pred_clean,
                    "exact_match": exact,
                    "char_edits": c_edits,
                    "ref_chars": len(ref_clean),
                    "word_edits": w_edits,
                    "ref_words": len(ref_clean.split()),
                }
            )

    elapsed = time.perf_counter() - t_start
    metrics = {
        "speaker": speaker,
        "clips": total_clips,
        "loss": total_loss / max(1, total_clips),
        "cer": total_char_edits / max(1, total_chars),
        "wer": total_word_edits / max(1, total_words),
        "sentence_acc": total_exact / max(1, total_clips),
        "exact_matches": total_exact,
        "char_edits": total_char_edits,
        "total_chars": total_chars,
        "word_edits": total_word_edits,
        "total_words": total_words,
        "elapsed_sec": elapsed,
        "ms_per_clip": (elapsed * 1000.0) / max(1, total_clips),
    }
    return metrics, records


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SilentSense on held-out speakers")
    parser.add_argument("--checkpoint", default="models/best.pt")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--out-dir", default="outputs/logs/full_grid_v1")
    parser.add_argument("--num-samples", type=int, default=10)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config(args.config)
    chars = extract_chars(cfg)

    splits = split_manifest(cfg)
    items = splits[args.split]
    if not items:
        raise RuntimeError(f"No clips found for split={args.split!r}")

    by_speaker: dict[str, list[dict]] = defaultdict(list)
    for item in items:
        by_speaker[item["speaker"]].append(item)
    speakers = sorted(by_speaker.keys())

    ckpt_path = Path(args.checkpoint)
    model = build_model(cfg).to(device)
    ckpt_meta = load_checkpoint(model, ckpt_path, device)
    criterion = build_ctc_loss()

    print(f"Checkpoint : {ckpt_path} | meta={ckpt_meta}")
    print(f"Device     : {device} | Split: {args.split} | Speakers: {speakers} ({len(items)} clips)")
    print(f"Vocab ({len(chars)}): {chars!r}\n")

    per_speaker: list[dict] = []
    all_records: list[dict] = []
    for spk in speakers:
        loader = make_loader(by_speaker[spk], cfg, train=False)
        metrics, recs = evaluate_speaker(spk, model, loader, criterion, device, chars)
        per_speaker.append(metrics)
        all_records.extend(recs)
        print(
            f"  [{spk}] clips={metrics['clips']:4d} | "
            f"loss={metrics['loss']:.4f} | "
            f"CER={metrics['cer']:.4f} | "
            f"WER={metrics['wer']:.4f} | "
            f"sent_acc={metrics['sentence_acc']:.4f} "
            f"({metrics['exact_matches']}/{metrics['clips']}) | "
            f"{metrics['elapsed_sec']:.1f}s"
        )

    total_clips = sum(m["clips"] for m in per_speaker)
    total_char_edits = sum(m["char_edits"] for m in per_speaker)
    total_chars = sum(m["total_chars"] for m in per_speaker)
    total_word_edits = sum(m["word_edits"] for m in per_speaker)
    total_words = sum(m["total_words"] for m in per_speaker)
    total_exact = sum(m["exact_matches"] for m in per_speaker)
    total_elapsed = sum(m["elapsed_sec"] for m in per_speaker)

    overall = {
        "split": args.split,
        "checkpoint": str(ckpt_path),
        "checkpoint_meta": ckpt_meta,
        "speakers": speakers,
        "clips": total_clips,
        "loss": sum(m["loss"] * m["clips"] for m in per_speaker) / max(1, total_clips),
        "cer": total_char_edits / max(1, total_chars),
        "wer": total_word_edits / max(1, total_words),
        "sentence_acc": total_exact / max(1, total_clips),
        "exact_matches": total_exact,
        "elapsed_sec": total_elapsed,
        "ms_per_clip": (total_elapsed * 1000.0) / max(1, total_clips),
        "per_speaker": per_speaker,
    }

    print("\n" + "=" * 72)
    print(
        f"OVERALL ({args.split.upper()}): clips={overall['clips']} | "
        f"loss={overall['loss']:.4f} | "
        f"CER={overall['cer']:.4f} ({overall['cer']*100:.2f}%) | "
        f"WER={overall['wer']:.4f} ({overall['wer']*100:.2f}%) | "
        f"Exact={overall['sentence_acc']*100:.2f}% ({overall['exact_matches']}/{overall['clips']})"
    )
    print("=" * 72)

    # Show sample predictions (up to half exact hits, half worst errors)
    hits = [r for r in all_records if r["exact_match"]]
    errs = sorted((r for r in all_records if not r["exact_match"]), key=lambda r: r["char_edits"], reverse=True)
    n_hits = min(len(hits), args.num_samples // 2)
    n_errs = min(len(errs), args.num_samples - n_hits)

    if n_hits:
        print(f"\nSample Exact Matches ({n_hits}):")
        for r in hits[:n_hits]:
            print(f"  [{r['speaker']}] '{r['pred']}'")

    if n_errs:
        print(f"\nHardest Errors ({n_errs}):")
        for r in errs[:n_errs]:
            print(
                f"  [{r['speaker']}] ref : '{r['ref']}'\n"
                f"        pred: '{r['pred']}'  (char_edits={r['char_edits']}, word_edits={r['word_edits']})"
            )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / f"{args.split}_metrics.json"
    preds_path = out_dir / f"{args.split}_predictions.jsonl"

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(overall, f, indent=2, default=str)

    with open(preds_path, "w", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r) + "\n")

    print(f"\nSaved metrics     -> {metrics_path}")
    print(f"Saved predictions -> {preds_path}")


if __name__ == "__main__":
    main()
