"""CTC loss, text encoding, and greedy decoding. Goes in src/training/loss.py."""
import torch
import torch.nn as nn

BLANK_ID = 0


def text_to_ids(text: str, characters: str) -> list[int]:
    """Encode text into 1-based token IDs (0 is reserved for CTC blank)."""
    char_to_id = {ch: i + 1 for i, ch in enumerate(characters)}
    return [char_to_id[ch] for ch in text.lower() if ch in char_to_id]


def ids_to_text(ids, characters: str) -> str:
    """Convert raw token IDs back to text (drops blank=0)."""
    id_to_char = {i + 1: ch for i, ch in enumerate(characters)}
    return "".join(id_to_char.get(int(i), "") for i in ids if int(i) != BLANK_ID)


def greedy_decode(logits: torch.Tensor, characters: str) -> list[str]:
    """Decode (B, T, C) logits using CTC collapse: merge repeats, then drop blank."""
    pred_ids = logits.argmax(dim=-1).cpu().tolist()  # (B, T)
    results = []
    for seq in pred_ids:
        collapsed = []
        prev = None
        for token_id in seq:
            if token_id != prev:
                if token_id != BLANK_ID:
                    collapsed.append(token_id)
                prev = token_id
        results.append(ids_to_text(collapsed, characters))
    return results


def build_ctc_loss() -> nn.CTCLoss:
    """Standard CTC loss with blank=0 and safe zero_infinity for short/noisy clips."""
    return nn.CTCLoss(blank=BLANK_ID, zero_infinity=True)
