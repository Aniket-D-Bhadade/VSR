# SilentSense: Visual Speech Recognition (VSR) & Automated Lip Reading

> **Motto:** *"Hear with your eyes — turning silent lip movements into accurate, time-synced captions."*

---

## 1. Project Overview
**SilentSense** is an end-to-end **Video-to-Text** deep learning system that predicts spoken words solely from silent video of a speaker's lip movements—with **no audio input**. By combining classical Computer Vision (**OpenCV**) with spatio-temporal deep learning (**3D-CNN + Bi-LSTM + CTC Loss**), this project demonstrates how modern AI models understand visual speech, align sequences without frame-level timestamps, and generate real-time subtitles.

### 🎯 The Final Product
The finished application will function as an **AI Lip-Reading & Dubbing Helper** capable of:
1. **Real-Time Webcam Captioning:** Detecting a speaker's mouth live, drawing a tracking overlay, and displaying predicted captions at the bottom of the video feed.
2. **Offline Video-to-Subtitle Export:** Processing silent `.mp4` / `.mpg` video clips and exporting timestamped **`.srt` subtitle files** ready to plug into dubbing, editing, or accessibility workflows.

---

## 2. What We Are Building (Scope & Phases)
Full open-vocabulary lip reading from random videos is extremely challenging due to *homophenes* (sounds like `p`, `b`, and `m` look nearly identical on the lips). To keep this project **achievable, educational, and portfolio-ready**, development is split into structured phases:

* **Phase 1 — Closed-Vocabulary Core (GRID Corpus):**
  Build and train a LipNet-style architecture on the structured **GRID Corpus** (34 speakers, 6-word sentences such as *"bin blue at f two now"*). Verify end-to-end learning with low Character Error Rate (CER) and Word Error Rate (WER).
* **Phase 2 — OpenCV Real-Time Overlay & Inference:**
  Deploy the trained `.pt` weights locally for smooth live webcam and video file inference with bounding-box stabilization, FPS counter, and subtitle rendering via `cv2.putText`.
* **Phase 3 — Dubbing Workflow Extension:**
  Add automatic `.srt` subtitle file generation with timestamps and explore lightweight post-processing (language model correction) to fix minor spelling or homophene errors.

---

## 3. System Architecture
Every silent video clip passes through a **4-stage pipeline**:

1. **The "Eyes" — Lip ROI Extraction (`OpenCV` + `MediaPipe Face Mesh`)**
   * Reads video frames and detects facial/mouth landmarks.
   * Crops, aligns, and stabilizes a fixed-size grayscale bounding box around the lips (e.g., `140 × 46` pixels) to remove head-movement and background noise.
   * Outputs a normalized spatio-temporal tensor: `(Batch, 1, 75 frames, 46 H, 140 W)`.

2. **The "Motion Detector" — Spatio-Temporal Feature Extractor (`3D-CNN`)**
   * Standard 2D convolutions only capture static shapes; **3D Convolutions (`Conv3d`)** slide across **height, width, and time** simultaneously.
   * Captures lip transitions (e.g., closed → open → rounded) and compresses each frame into a rich feature vector.

3. **The "Context Reader" — Sequence Modeling (`Bidirectional LSTM / GRU`)**
   * Reads the sequence of 75 motion vectors both **forward** (past → future) and **backward** (future → past).
   * Uses surrounding sentence rhythm and context to resolve visually ambiguous sounds (*homophenes*).

4. **The "Translator" — Alignment & Decoding (`CTC Loss`)**
   * Outputs per-frame character probabilities (`a–z`, `space`, and `blank`).
   * **Connectionist Temporal Classification (CTC)** removes the need for manual millisecond-level labels, automatically collapsing repeated characters and blanks into clean text:
     * *Raw output:* `b - b - i - n - - b - l - u - e`
     * *Decoded caption:* `"bin blue"`

---

## 4. Project Directory Structure

```text
silent-sense-vsr/
├── configs/
│   └── config.yaml              # Hyperparameters (batch_size, lr, epochs, crop size, paths)
├── data/                        # Ignored in Git (.gitignore)
│   ├── raw/                     # Original untouched dataset (e.g., GRID videos)
│   ├── processed/               # Cropped 140x46 lip ROI tensors & train/val splits
│   └── interim/                 # Temporary preprocessing artifacts
├── models/                      # Saved checkpoints & exported weights (.pt / .onnx)
│   └── best_model.pt
├── notebooks/
│   ├── 01_eda.ipynb             # Dataset exploration & sample lip-crop visualization
│   └── 02_prototype.ipynb       # Quick experiments before moving code to src/
├── src/                         # Modular, production-style Python source code
│   ├── __init__.py
│   ├── data/
│   │   ├── preprocess.py        # OpenCV + MediaPipe lip cropping pipeline
│   │   └── dataset.py           # PyTorch Dataset & DataLoader
│   ├── models/
│   │   └── architecture.py      # 3D-CNN + Bi-LSTM network definition
│   ├── training/
│   │   ├── train.py             # Training & validation loop + checkpoint saving
│   │   ├── loss.py              # CTC Loss wrapper
│   │   └── evaluate.py          # CER, WER & greedy/beam decoding metrics
│   ├── inference/
│   │   └── predict.py           # Live webcam / video inference + .srt export
│   └── utils/
│       ├── config.py            # YAML config loader
│       └── logger.py            # Logging / TensorBoard utilities
├── outputs/
│   ├── logs/                    # Training curves & TensorBoard logs
│   └── predictions/             # Output captioned videos & generated .srt files
├── tests/
│   └── test_model_shape.py      # Tensor shape sanity checks
├── .gitignore
├── pyproject.toml               # Dependencies (managed via uv)
└── README.md
