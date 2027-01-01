"""
Live webcam Visual Speech Recognition (SilentSense) inference.

Controls:
  R : Record a 3-second clip (resampled to 75 frames @ 25 FPS) and predict
  C : Toggle continuous rolling-window mode
  Q : Quit
"""

from __future__ import annotations

import argparse
import collections
import time
from collections.abc import Mapping
from pathlib import Path

import cv2
import numpy as np
import torch

from src.models.architecture import build_model
from src.training.loss import greedy_decode
from src.utils.config import load_config

# Standard MediaPipe outer-lip landmark indices (468-landmark topology)
OUTER_LIP_IDXS = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
    291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
]

TARGET_W = 140
TARGET_H = 46
TARGET_FRAMES = 75   # 3.0s @ 25 FPS
TARGET_FPS = 25.0
FALLBACK_CHARS = "abcdefghijklmnopqrstuvwxyz "


class MouthExtractor:
    """Extracts a (46, 140) uint8 grayscale mouth crop using MediaPipe."""

    def __init__(self, task_model_path: str | None = None, pad_ratio: float = 0.25):
        self.pad_ratio = pad_ratio
        self.use_tasks = False
        self._detector = None

        # Prefer MediaPipe Tasks API (FaceLandmarker), matching LiteRT logs
        if task_model_path and Path(task_model_path).exists():
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            base_opts = mp_python.BaseOptions(model_asset_path=task_model_path)
            opts = vision.FaceLandmarkerOptions(
                base_options=base_opts,
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self._detector = vision.FaceLandmarker.create_from_options(opts)
            self._mp_image_cls = mp.Image
            self._mp_image_format = mp.ImageFormat.SRGB
            self.use_tasks = True
        else:
            import mediapipe as mp

            self._detector = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )

    def _landmarks_to_crop(
        self, frame_bgr: np.ndarray, landmarks
    ) -> tuple[np.ndarray | None, tuple[int, int, int, int] | None]:
        h, w = frame_bgr.shape[:2]
        xs = [int(landmarks[i].x * w) for i in OUTER_LIP_IDXS]
        ys = [int(landmarks[i].y * h) for i in OUTER_LIP_IDXS]

        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)

        cx = (x_min + x_max) / 2.0
        cy = (y_min + y_max) / 2.0
        box_w = max(1.0, (x_max - x_min) * (1.0 + 2.0 * self.pad_ratio))
        box_h = max(1.0, (y_max - y_min) * (1.0 + 2.0 * self.pad_ratio))

        # Match the 140:46 target aspect ratio so lips are not stretched
        target_ar = TARGET_W / TARGET_H
        if (box_w / box_h) < target_ar:
            box_w = box_h * target_ar
        else:
            box_h = box_w / target_ar

        x1 = max(0, int(round(cx - box_w / 2.0)))
        y1 = max(0, int(round(cy - box_h / 2.0)))
        x2 = min(w, int(round(cx + box_w / 2.0)))
        y2 = min(h, int(round(cy + box_h / 2.0)))

        if x2 - x1 < 10 or y2 - y1 < 6:
            return None, None

        crop_bgr = frame_bgr[y1:y2, x1:x2]
        crop_gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        crop_resized = cv2.resize(
            crop_gray, (TARGET_W, TARGET_H), interpolation=cv2.INTER_AREA
        )
        return crop_resized, (x1, y1, x2, y2)

    def extract(
        self, frame_bgr: np.ndarray
    ) -> tuple[np.ndarray | None, tuple[int, int, int, int] | None]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if self.use_tasks:
            mp_img = self._mp_image_cls(image_format=self._mp_image_format, data=rgb)
            res = self._detector.detect(mp_img)
            if not res.face_landmarks:
                return None, None
            return self._landmarks_to_crop(frame_bgr, res.face_landmarks[0])

        res = self._detector.process(rgb)
        if not res.multi_face_landmarks:
            return None, None
        return self._landmarks_to_crop(frame_bgr, res.multi_face_landmarks[0].landmark)

    def close(self) -> None:
        if self._detector is not None and hasattr(self._detector, "close"):
            self._detector.close()


def extract_chars(cfg) -> str:
    """Pulls the character vocabulary string from the loaded config."""
    if isinstance(cfg, Mapping):
        data_cfg = cfg.get("data", {})
        if isinstance(data_cfg, Mapping) and data_cfg.get("characters"):
            return data_cfg["characters"]
        if cfg.get("characters"):
            return cfg["characters"]
    else:
        data_cfg = getattr(cfg, "data", None)
        chars = getattr(data_cfg, "characters", None) or getattr(cfg, "characters", None)
        if chars:
            return chars

    print(f"[WARN] 'characters' not found in config; falling back to {FALLBACK_CHARS!r}")
    return FALLBACK_CHARS


def resample_frames(frames: list[np.ndarray], target_len: int = TARGET_FRAMES) -> np.ndarray:
    """Resamples a variable-length list of (46, 140) frames to exactly target_len."""
    n = len(frames)
    if n == 0:
        return np.zeros((target_len, TARGET_H, TARGET_W), dtype=np.uint8)
    if n == target_len:
        return np.stack(frames, axis=0)
    idxs = np.linspace(0, n - 1, target_len).round().astype(np.int64)
    return np.stack([frames[i] for i in idxs], axis=0)


def normalize_clip(clip_uint8: np.ndarray, mean: float | None, std: float | None) -> torch.Tensor:
    """Converts (75, 46, 140) uint8 -> (1, 1, 75, 46, 140) float32 tensor."""
    clip = clip_uint8.astype(np.float32) / 255.0
    if mean is not None and std is not None and std > 0:
        clip = (clip - mean) / std
    return torch.from_numpy(clip).unsqueeze(0).unsqueeze(0)


def load_model(
    checkpoint_path: str, config_path: str, device: torch.device
) -> tuple[torch.nn.Module, str]:
    cfg = load_config(config_path)
    chars = extract_chars(cfg)

    model = build_model(cfg).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if isinstance(ckpt, dict):
        state_dict = ckpt
        for key in ("model_state_dict", "model", "state_dict"):
            if key in ckpt:
                state_dict = ckpt[key]
                break
    else:
        state_dict = ckpt

    model.load_state_dict(state_dict)
    model.eval()
    return model, chars


@torch.no_grad()
def predict_clip(
    model: torch.nn.Module,
    clip_uint8: np.ndarray,
    device: torch.device,
    chars: str,
    mean: float | None = None,
    std: float | None = None,
) -> tuple[str, float]:
    t0 = time.perf_counter()
    x = normalize_clip(clip_uint8, mean, std).to(device, non_blocking=True)
    with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
        logits = model(x)  # Expected: (1, 75, 28)
    text = greedy_decode(logits, chars)[0]
    ms = (time.perf_counter() - t0) * 1000.0
    return text, ms


def draw_hud(
    frame: np.ndarray,
    mouth: np.ndarray | None,
    bbox: tuple[int, int, int, int] | None,
    mode: str,
    status: str,
    prediction: str,
    fps: float,
    infer_ms: float,
) -> None:
    h, w = frame.shape[:2]

    if bbox is not None:
        x1, y1, x2, y2 = bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 180), 2)

    # Top-left preview of the exact mouth crop fed to the model
    if mouth is not None and h > 10 + TARGET_H and w > 10 + TARGET_W:
        preview = cv2.cvtColor(mouth, cv2.COLOR_GRAY2BGR)
        frame[10 : 10 + TARGET_H, 10 : 10 + TARGET_W] = preview
        cv2.rectangle(frame, (10, 10), (10 + TARGET_W, 10 + TARGET_H), (255, 255, 255), 1)

    cv2.putText(
        frame,
        f"Mode: {mode} | {status} | {fps:.1f} FPS | Infer: {infer_ms:.0f}ms",
        (10, 82),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 0),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "Keys: [R] Record 3s  [C] Continuous  [Q] Quit",
        (10, 106),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (200, 200, 200),
        1,
        cv2.LINE_AA,
    )

    # Prediction banner at bottom
    cv2.rectangle(frame, (0, h - 54), (w, h), (15, 15, 15), -1)
    cv2.putText(
        frame,
        f"Pred: {prediction}",
        (14, h - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 120),
        2,
        cv2.LINE_AA,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Live webcam VSR inference")
    parser.add_argument("--checkpoint", default="models/best.pt")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument(
        "--task-model",
        default="data/face_landmarker.task",
        help="Path to MediaPipe face_landmarker.task file",
    )
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument(
        "--stride",
        type=int,
        default=15,
        help="Frames between predictions in continuous mode",
    )
    parser.add_argument(
        "--record-sec",
        type=float,
        default=3.0,
        help="Clip duration when pressing [R]",
    )
    parser.add_argument("--pad", type=float, default=0.25)
    parser.add_argument(
        "--mean",
        type=float,
        default=None,
        help="Optional dataset mean (match dataset.py)",
    )
    parser.add_argument(
        "--std",
        type=float,
        default=None,
        help="Optional dataset std (match dataset.py)",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading model from {args.checkpoint} on {device}...")
    model, chars = load_model(args.checkpoint, args.config, device)
    print(f"Loaded vocab ({len(chars)} chars): {chars!r}")

    extractor = MouthExtractor(task_model_path=args.task_model, pad_ratio=args.pad)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam index {args.camera}")
    cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)

    rolling_buf: collections.deque[np.ndarray] = collections.deque(maxlen=TARGET_FRAMES)
    record_buf: list[np.ndarray] = []
    recording = False
    record_start = 0.0
    continuous = False

    prediction = "Press [R] and speak a GRID sentence"
    infer_ms = 0.0
    frame_count = 0
    prev_t = time.perf_counter()
    fps = TARGET_FPS

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            now = time.perf_counter()
            dt = now - prev_t
            prev_t = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt)

            mouth, bbox = extractor.extract(frame)
            if mouth is not None:
                rolling_buf.append(mouth)
                frame_count += 1
                if recording:
                    record_buf.append(mouth)

            if recording:
                elapsed = now - record_start
                status = f"RECORDING {elapsed:.1f}/{args.record_sec:.1f}s ({len(record_buf)} frames)"
                if elapsed >= args.record_sec:
                    recording = False
                    if len(record_buf) >= 10:
                        clip = resample_frames(record_buf, TARGET_FRAMES)
                        prediction, infer_ms = predict_clip(
                            model, clip, device, chars, args.mean, args.std
                        )
                        print(f"[{time.strftime('%H:%M:%S')}] (RECORD) {prediction}  [{infer_ms:.0f}ms]")
                    else:
                        prediction = "No face detected during recording"
                    record_buf.clear()
            elif continuous:
                status = f"Buffer {len(rolling_buf)}/{TARGET_FRAMES}"
                if len(rolling_buf) == TARGET_FRAMES and frame_count % args.stride == 0:
                    clip = np.stack(list(rolling_buf), axis=0)
                    prediction, infer_ms = predict_clip(
                        model, clip, device, chars, args.mean, args.std
                    )
                    print(f"[{time.strftime('%H:%M:%S')}] (CONTINUOUS) {prediction}  [{infer_ms:.0f}ms]")
            else:
                status = f"Ready (face={'yes' if mouth is not None else 'no'})"

            mode_label = "RECORD" if recording else ("CONTINUOUS" if continuous else "IDLE")
            draw_hud(frame, mouth, bbox, mode_label, status, prediction, fps, infer_ms)

            cv2.imshow("SilentSense Live", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("r") and not recording:
                continuous = False
                recording = True
                record_buf.clear()
                record_start = time.perf_counter()
                prediction = "Listening..."
            elif key == ord("c"):
                recording = False
                record_buf.clear()
                continuous = not continuous
    finally:
        extractor.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
