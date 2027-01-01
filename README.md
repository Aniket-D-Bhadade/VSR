# SilentSense — Visual Speech Recognition (Automated Lip Reading)

**SilentSense** is an end-to-end Visual Speech Recognition (VSR) system built with PyTorch, OpenCV, and MediaPipe. It reads silent lip movements from 3-second mouth-crop sequences (75 frames at 25 FPS) and decodes spoken phrases using a **3D-CNN + Bidirectional GRU (`LipNet`)** trained with **CTC loss** on the speaker-disjoint **GRID Audio-Visual Speech Corpus**.

Designed and trained locally on a **4 GB VRAM laptop GPU (NVIDIA GeForce RTX 3050)** under Arch Linux using mixed precision (AMP) and CPU-side CTC sequence lengths.

---

## Key Highlights

- **Held-out test accuracy (3,000 unseen clips — `s32`, `s33`, `s34`):** `CER = 8.08%`, `WER = 18.78%`, `Exact sentence match = 26.13%` (`784/3000`), `loss = 0.3389` using greedy decoding (no language model), completing in **18.2s** (**~6.1 ms/clip**).
- **Peak validation accuracy (Epoch 21, `models/best.pt`):** `CER = 6.17%` (`0.0617`), `WER = 15.71%` (`0.1571`), `val_loss = 0.2394` on unseen speakers (`s30`, `s31`).
- **Compact model & footprint:** `4,274,940` parameters, `~465 MB` steady-state training VRAM (`~738 MB` peak), `~275s` (~4.6 min) per epoch on an RTX 3050 (4 GB).
- **Real-time webcam inference:** `src/inference/live_cam.py` runs MediaPipe `FaceLandmarker` mouth cropping, FPS/length resampling, and GPU inference in **~8 ms per clip** (after initial CUDA warmup) with both on-screen HUD captions and timestamped terminal logs.

---

## Project Structure

```text
VSR/
├── configs/
│   └── config.yaml                 # Training, data, and model configuration
├── data/                           # Preprocessed .npy clips and manifest.json
├── models/
│   ├── best.pt                     # Best validation checkpoint (Epoch 21)
│   └── face_landmarker.task        # MediaPipe Face Landmarker model
├── notebooks/
│   ├── 01_eda.ipynb                # Dataset exploration
│   └── ...                         # Prototyping notebook
├── outputs/
│   └── logs/
│       └── full_grid_v1/
│           ├── metrics.csv         # Per-epoch loss, CER, WER, LR, timing, VRAM
│           ├── predictions.jsonl   # Logged validation sample transcripts
│           ├── curves.png          # 3-panel training curve plot
│           ├── test_metrics.json   # Held-out test metrics (per-speaker & overall)
│           └── test_predictions.jsonl # All 3,000 test predictions & edit counts
├── src/
│   ├── data/
│   │   ├── dataset.py              # Dataset loader and manifest splitting
│   │   └── preprocess.py           # MediaPipe mouth-crop extraction pipeline
│   ├── inference/
│   │   ├── live_cam.py             # Real-time webcam VSR (record & continuous)
│   │   └── predict.py              # Placeholder for standalone file inference
│   ├── models/
│   │   └── architecture.py         # LipNet 3D-CNN + Bi-GRU & build_model(cfg)
│   ├── training/
│   │   ├── evaluate.py             # Per-speaker & overall val/test evaluation
│   │   ├── loss.py                 # CTC loss, text/ID helpers, greedy_decode
│   │   ├── plot_logs.py            # Headless matplotlib curve generator
│   │   └── train.py                # AMP training loop, checkpointing, logging
│   └── utils/
│       ├── config.py               # YAML config loader
│       └── logger.py               # Logging utilities
├── tests/                          # Model unit tests
├── gpu_log.csv                     # GPU telemetry log
├── pyproject.toml
└── README.md
```

---

## Dataset — GRID Audio-Visual Speech Corpus

All 33 available speakers (`s1`–`s34`, excluding `s21`) are preprocessed into grayscale mouth-crop NumPy arrays (`uint8`, shape `75 × 46 × 140`, ~15 GB total) and indexed via `manifest.json`.

### Speaker-Disjoint Split

| Split | Speakers | Clips | Status |
| :--- | :--- | :---: | :--- |
| **Train** | 28 speakers | 27,980 | Used for training |
| **Validation** | `s30`, `s31` | 2,000 | Used for checkpoint selection (`models/best.pt`) |
| **Test** | `s32`, `s33`, `s34` | 3,000 | Evaluated (`outputs/logs/full_grid_v1/test_metrics.json`) |
| **Total** | 33 speakers | **32,980** | Verified in `manifest.json` |

### GRID Grammar (51 Unique Words)

Every GRID utterance follows a fixed 6-slot template:

| Slot | Allowed Words |
| :--- | :--- |
| **1. Command** | `bin`, `lay`, `place`, `set` |
| **2. Color** | `blue`, `green`, `red`, `white` |
| **3. Preposition** | `at`, `by`, `in`, `with` |
| **4. Letter** | `a`–`z` *(excluding `w`)* |
| **5. Digit** | `zero`–`nine` |
| **6. Adverb** | `again`, `now`, `please`, `soon` |

---

## Architecture & Training Setup

- **Model (`src/models/architecture.py`):** `LipNet` (`build_model(cfg)`) — 3D-CNN visual frontend + 2-layer Bidirectional GRU sequence encoder (`4,274,940` parameters).
- **Output vocabulary (28 CTC classes):** `blank=0` + 27 characters (`'abcdefghijklmnopqrstuvwxyz '`).
- **Loss & Decoding (`src/training/loss.py`):** `nn.CTCLoss` (`build_ctc_loss()`) with CPU-side sequence lengths and greedy character decoding (`greedy_decode(logits, characters)`).
- **Precision & Memory:** PyTorch Automatic Mixed Precision (`AMP`) on CUDA (`~465 MB` steady-state VRAM; `~738 MB` peak), gradient accumulation `accum=1`.
- **Training Schedule (`full_grid_v1`):**
  - **Epochs 1–20:** Learning rate `1.0e-4` (reached `CER=0.0679`, `WER=0.1696`, `val_loss=0.2602` at Epoch 19 before spiking at Epoch 20).
  - **Epochs 20–28 (resumed from `models/best.pt`):** Learning rate dropped to `3.0e-5`, immediately stabilizing validation loss and reaching the overall peak at **Epoch 21**.

---

## Training Results (`full_grid_v1`)

![Training Curves](outputs/logs/full_grid_v1/curves.png)

### Key Milestones

| Epoch | LR | Train Loss | Val Loss | CER | WER | Time (s) | VRAM (MB) | Notes |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `1.00e-04` | `1.9428` | `1.4121` | `0.5692` | `0.9867` | 272.4 | 688.4 | Initial epoch |
| 5 | `1.00e-04` | `0.6058` | `0.5339` | `0.1858` | `0.4188` | 273.9 | 465.5 | Rapid convergence |
| 10 | `1.00e-04` | `0.2785` | `0.3080` | `0.1003` | `0.2681` | 274.4 | 465.5 | Passed 10% CER |
| 14 | `1.00e-04` | `0.1888` | `0.2538` | `0.0779` | `0.2056` | 273.0 | 465.5 | Pre-resume val loss low |
| 19 | `1.00e-04` | `0.1301` | `0.2602` | `0.0679` | `0.1696` | 271.6 | 465.5 | Best at `1e-4` |
| 20 *(old)* | `1.00e-04` | `0.1229` | `0.3194` | `0.0748` | `0.1733` | 271.9 | 465.5 | LR overshoot spike |
| 20 *(resumed)* | `3.00e-05` | `0.1061` | `0.2672` | `0.067` | `0.167` | 276.4 | 738.0 | Stabilized after LR drop |
| **21** | **`3.00e-05`** | **`0.0992`** | **`0.2394`** | **`0.062`** | **`0.157`** | **275.2** | **465.0** | **Best (`models/best.pt`)** |
| 25 | `3.00e-05` | `0.0825` | `0.2662` | `0.063` | `0.156` | 275.2 | 465.0 | Lowest single-epoch WER |
| 28 | `3.00e-05` | `0.0712` | `0.3067` | `0.069` | `0.163` | 271.9 | 465.0 | Mild overfitting; stopped |

### Observations

- **Validation sample (`full_grid_v1`, Epoch 21):**
  - `ref : 'bin blue at c three now'`
  - `pred: 'bin blue in d three now'`
  *(Short, visually similar sounds like `at`/`in` and `c`/`d` account for most remaining errors on unseen speakers.)*
- **Reference comparison (unseen-speaker GRID):** With greedy decoding only (no language model), validation **6.17% CER / 15.71% WER** sits in line with the LipNet paper's `Baseline-NoLM` unseen-speaker benchmark (6.7% CER / 13.6% WER; full LipNet with beam search + LM reached 6.4% CER / 11.4% WER; hearing-impaired human baseline: 47.7% WER).
- **Overfitting protection:** Validation loss drifted past `0.30` in Epochs 27–28 while train loss dropped to `0.0712`, confirming convergence around Epoch 21. `models/best.pt` automatically retained Epoch 21 based on `(CER, val_loss)`.

---

## Held-Out Test Evaluation (`s32`, `s33`, `s34`)

Final evaluation of **`models/best.pt` (Epoch 21)** on the untouched 3,000-clip speaker-disjoint test split using pure greedy decoding (no language model or grammar constraint):

| Split / Speaker | Clips | Loss | CER | WER | Exact Sentence Match | Eval Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Validation (`s30`, `s31`)** | 2,000 | `0.2394` | `6.17%` | `15.71%` | — | — |
| **Test — `s32`** | 1,000 | `0.3334` | `7.01%` | `15.78%` | `30.20%` (`302/1000`) | 6.5s |
| **Test — `s33`** | 1,000 | `0.4365` | `10.43%` | `23.53%` | `16.50%` (`165/1000`) | 5.9s |
| **Test — `s34`** | 1,000 | `0.2468` | `6.79%` | `17.02%` | `31.70%` (`317/1000`) | 5.8s |
| **Test — Overall** | **3,000** | **`0.3389`** | **`8.08%`** | **`18.78%`** | **`26.13%` (`784/3000`)** | **18.2s** |

- **Throughput:** **~6.1 ms/clip** on CUDA across all 3,000 test clips.
- **Per-speaker generalization:** `s32` (`15.78%` WER) and `s34` (`17.02%` WER) closely track validation (`15.71%` WER). Most of the gap between val and test comes from **`s33`** (`23.53%` WER, `0.4365` loss), which is typical when one unseen speaker has faster pace, softer articulation, or different framing/lighting.
- **Exact sentence match:** At `81.22%` word accuracy across 6 independent word slots per sentence, $0.8122^6 \approx 28.7\%$, closely matching the observed `26.13%`.
- **Saved outputs:** `outputs/logs/full_grid_v1/test_metrics.json` and `outputs/logs/full_grid_v1/test_predictions.jsonl`.

### Sample Test Predictions

**Exact matches (first 5 in evaluation order):**
```text
[s32] 'bin blue by j one please'
[s32] 'bin blue by j two again'
[s32] 'bin blue by j zero soon'
[s32] 'bin blue by p three now'
[s32] 'bin blue by p four soon'
```

**Hardest errors (highest character edit distance):**
```text
[s34] ref : 'place white by g seven now'
      pred: 'lay red an i nhrne now'        (char_edits=16, word_edits=5)
[s33] ref : 'place blue in l three soon'
      pred: 'slay gheed at i wo soon'       (char_edits=15, word_edits=5)
[s34] ref : 'place white at g three now'
      pred: 'sety green it i tine now'      (char_edits=15, word_edits=5)
[s34] ref : 'set white with m zero soon'
      pred: 'place red wit v four soon'     (char_edits=15, word_edits=5)
[s34] ref : 'set white with s five please'
      pred: 'lay greed in i none please'    (char_edits=15, word_edits=5)
```

*(Notice the greedy CTC non-word artifacts—`nhrne`, `gheed`, `greed`, `sety`, `tine`, `wit`, `wo`—indicating significant headroom from adding CTC beam search with a GRID grammar/language model without retraining.)*

---

## Environment Setup

Activate the project's CUDA-enabled Python virtual environment:

```bash
source ~/ml-env/bin/activate
```

Ensure `models/face_landmarker.task` is present for live webcam inference (newer MediaPipe releases use the Tasks API `FaceLandmarker` rather than the legacy `mp.solutions.face_mesh` module). If missing, download it with:

```bash
curl -L -o models/face_landmarker.task \
  [https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task)
```

---

## Usage

### 1. Training & Resuming

To resume training from the best checkpoint with a lowered learning rate:

```bash
python -m src.training.train --resume models/best.pt --lr 3e-5 --epochs 28 --run-name full_grid_v1
```

### 2. Plot Training Curves

Generate `outputs/logs/full_grid_v1/curves.png` (3-panel loss, CER/WER, and learning rate figure):

```bash
python -m src.training.plot_logs outputs/logs/full_grid_v1
xdg-open outputs/logs/full_grid_v1/curves.png
```

> **Note:** Because Epoch 20 was run twice (once at `1e-4` and once resumed at `3e-5`), `curves.png` shows a small vertical step at Epoch 20. To produce a clean curve keeping only the latest entry per epoch:
>
> ```bash
> python -c "import csv; rows=list(csv.DictReader(open('outputs/logs/full_grid_v1/metrics.csv'))); dedup={r['epoch']:r for r in rows}; w=csv.DictWriter(open('outputs/logs/full_grid_v1/metrics.csv','w',newline=''), fieldnames=rows[0].keys()); w.writeheader(); w.writerows(dedup.values())"
> python -m src.training.plot_logs outputs/logs/full_grid_v1
> ```

### 3. Held-Out Test Evaluation

Evaluate `models/best.pt` on the unseen test speakers (`s32`, `s33`, `s34`) and write per-speaker/overall metrics and predictions to `outputs/logs/full_grid_v1/`:

```bash
python -m src.training.evaluate --checkpoint models/best.pt --split test
```

*(Pass `--split val` to verify against `s30`/`s31`, `--out-dir` to change the output path, `--num-samples` to adjust printed examples, or `--config` for an alternate config file.)*

### 4. Live Webcam Inference

Run real-time lip reading using OpenCV and MediaPipe `FaceLandmarker`:

```bash
python -m src.inference.live_cam \
  --checkpoint models/best.pt \
  --task-model models/face_landmarker.task
```

#### Interactive Controls

| Key | Action |
| :---: | :--- |
| **`R`** | Record a 3-second clip (resampled to `75` frames @ `25 FPS`) and run inference |
| **`C`** | Toggle continuous rolling-window mode (`75`-frame buffer, inferred every `--stride` frames) |
| **`Q`** | Quit and release the camera |

Predictions appear simultaneously in the bottom **on-screen caption banner** (alongside a top-left preview of the exact `46 × 140` grayscale mouth crop fed to the model) and as **timestamped terminal logs** with inference latency:

```text
 (RECORD) bin white with y none soon  [428ms]
 (RECORD) place gree with r tour soon  [8ms]
```

#### CLI Options (`live_cam.py`)

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--checkpoint` | `models/best.pt` | Path to trained model checkpoint |
| `--config` | `configs/config.yaml` | Path to config YAML |
| `--task-model` | `data/face_landmarker.task` | Path to MediaPipe `.task` file (pass `models/face_landmarker.task`) |
| `--camera` | `0` | OpenCV camera index |
| `--stride` | `15` | Frames between predictions in continuous mode |
| `--record-sec` | `3.0` | Recording window length (seconds) for `R` mode |
| `--pad` | `0.25` | Bounding-box padding ratio around outer lip landmarks |
| `--mean` | `None` | Optional normalization mean (must match `dataset.py`) |
| `--std` | `None` | Optional normalization std (must match `dataset.py`) |

> **Runtime notes:**
> - Always pass `--task-model models/face_landmarker.task`; omitting it or pointing to a missing path triggers a fallback to `mp.solutions.face_mesh`, which is unavailable in newer MediaPipe builds.
> - On Wayland desktops, OpenCV may print a `Could not find the Qt platform plugin "wayland"` warning before falling back to X11/XWayland; this does not affect inference.
> - If `characters` is not exposed under `data.characters` or top-level `characters` in `configs/config.yaml`, `live_cam.py` logs a warning and falls back to `'abcdefghijklmnopqrstuvwxyz '` (matching the trained vocabulary order).

---

## Known Limitations

- **Closed-domain vocabulary (GRID only):** Although the 28-class CTC head can output arbitrary letter strings, the Bi-GRU learned GRID's 51-word, 6-slot template during training. Free conversational speech outside GRID is mapped to the closest-looking GRID phrase (e.g., `bin white with y none soon`).
- **Greedy decoding artifacts:** Raw argmax CTC decoding does not enforce a dictionary or grammar, occasionally producing near-miss spellings (`gree` → `green`, `tour` → `four`, `none` → `nine`, or test artifacts like `gheed`/`nhrne`/`wit`).
- **Sensitivity to domain shift:** Lighting, camera angle, webcam frame rate, and crop padding differ from studio GRID videos and affect live accuracy.

---

## Next Steps

1. **CTC beam search + language model decoding:** Add prefix beam search with a GRID grammar or character/word LM to eliminate non-word typos (`gheed`/`nhrne`/`gree`/`tour`/`none`) and lower WER without retraining.
2. **Error diagnostics:** Inspect per-slot error rates and viseme confusions across `outputs/logs/full_grid_v1/test_predictions.jsonl` (especially for outlier speaker `s33`).
3. **Standalone video inference:** Implement `src/inference/predict.py` for offline `.mp4`/`.npy` file prediction using the shared `build_model` / `greedy_decode` helpers.
4. **Config cleanup:** Ensure `configs/config.yaml` explicitly matches the `characters` key read by `live_cam.py` and `evaluate.py` so no fallback warning is logged, and verify normalization/padding in `live_cam.py` matches `src/data/preprocess.py` and `src/data/dataset.py`.
5. **Open-vocabulary extension (future):** General conversational lip reading requires much larger wild datasets (e.g., LRS2/LRS3) and pretrained audio-visual encoders rather than training from scratch on GRID.
