"""Raw GRID videos -> mouth crops (.npy, uint8, 75x46x140) + manifest.json.

Run:  python -m src.data.preprocess [--limit 20] [--overwrite]
"""
import argparse
import json
import re
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from tqdm import tqdm

from src.utils.config import load_config
import os
os.environ.setdefault("CPUPROFILE_FREQUENCY", "0")


# Face Mesh landmark ids around the outer lip
LIP_IDS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
           291, 409, 270, 269, 267, 0, 37, 39, 40, 185]


class MouthDetector:
    """Find (center_x, center_y, mouth_width) in pixels for one frame."""

    def __init__(self, cfg):
        model = cfg["paths"]["face_landmarker"]
        if not model.exists():                       # one-time download
            model.parent.mkdir(parents=True, exist_ok=True)
            print("Downloading face landmarker model...")
            urllib.request.urlretrieve(cfg["paths"]["face_landmarker_url"], model)
        vision = mp.tasks.vision
        self.landmarker = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1))

    def __call__(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)     # OpenCV is BGR, MediaPipe RGB
        result = self.landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if not result.face_landmarks:
            return None
        h, w = frame_bgr.shape[:2]
        # Landmarks are 0..1 fractions of the image, so scale to pixels
        pts = np.array([(result.face_landmarks[0][i].x * w,
                         result.face_landmarks[0][i].y * h) for i in LIP_IDS])
        cx, cy = pts.mean(axis=0)
        width = pts[:, 0].max() - pts[:, 0].min()
        return float(cx), float(cy), float(width)

    def close(self):
        self.landmarker.close()


def fix_length(items, n):
    """Force exactly n frames: cut extras, or repeat the last one."""
    items = list(items[:n])
    return items + [items[-1]] * (n - len(items))


def crop_mouth(grays, detections, cfg):
    """Stabilised crops (T, H, W) from grayscale frames. None if too few faces."""
    v = cfg["video"]
    found = [i for i, d in enumerate(detections) if d is not None]
    if not found or len(found) / len(grays) < v["min_detect_ratio"]:
        return None
    values = np.array([detections[i] for i in found])        # (found, 3)
    t = np.arange(len(grays))
    # Fill missed frames by interpolating between neighbours
    cx, cy, mw = (np.interp(t, found, values[:, k]) for k in range(3))

    k = v["smooth_window"]                                   # moving average over time
    def smooth(x):
        padded = np.pad(x, (k // 2, k - 1 - k // 2), mode="edge")
        return np.convolve(padded, np.ones(k) / k, mode="valid")
    cx, cy = smooth(cx), smooth(cy)

    # ONE box size per clip, so the mouth doesn't appear to zoom while talking
    box_w = int(round(np.median(mw) * v["crop_scale"]))
    box_h = int(round(box_w * v["crop_height"] / v["crop_width"]))  # keep aspect ratio

    crops = []
    for gray, x, y in zip(grays, cx, cy):
        patch = cv2.getRectSubPix(gray, (box_w, box_h), (float(x), float(y)))  # handles edges
        crops.append(cv2.resize(patch, (v["crop_width"], v["crop_height"])))
    return np.stack(crops).astype(np.uint8)


def read_video(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames


def parse_align(path):
    """Each line is 'start end word'. Drop the silence markers."""
    words = [line.split()[2] for line in path.read_text().splitlines() if line.strip()]
    return " ".join(w for w in words if w not in ("sil", "sp"))

def index_files(raw_dir, suffix):
    """{(speaker, clip_id): path}, whatever folder layout the zips produced."""
    found = {}
    for path in raw_dir.rglob(f"*{suffix}"):
        speakers = [
            m.group(1)
            for p in path.relative_to(raw_dir).parts
            if (m := re.fullmatch(r"(s\d+)(?:_processed)?", p))
        ]
        if speakers:
            found[(speakers[-1], path.stem)] = path
    return found



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="only the first N clips")
    parser.add_argument("--overwrite", action="store_true", help="redo after changing crop settings")
    args = parser.parse_args()

    cfg = load_config()
    raw, out = cfg["paths"]["raw_dir"], cfg["paths"]["processed_dir"]
    videos, aligns = index_files(raw, ".mpg"), index_files(raw, ".align")
    keys = sorted(k for k in videos if k in aligns and k[0] in cfg["data"]["speakers"])
    if not keys:
        raise SystemExit(f"No video+align pairs for {cfg['data']['speakers']} in {raw}")
    keys = keys[: args.limit]

    detector = MouthDetector(cfg)
    manifest, skipped = [], 0
    for speaker, clip_id in tqdm(keys):
        rel = f"{speaker}/{clip_id}.npy"
        target = out / rel
        if args.overwrite or not target.exists():
            frames = read_video(videos[(speaker, clip_id)])
            crops = None
            if frames:
                frames = fix_length(frames, cfg["video"]["num_frames"])
                grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
                crops = crop_mouth(grays, [detector(f) for f in frames], cfg)
            if crops is None:
                skipped += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            np.save(target, crops)
        # Relative path, so the folder still works after uploading to Colab
        manifest.append({"speaker": speaker, "id": clip_id, "file": rel,
                         "text": parse_align(aligns[(speaker, clip_id)])})
    detector.close()

    cfg["paths"]["manifest"].parent.mkdir(parents=True, exist_ok=True)
    cfg["paths"]["manifest"].write_text(json.dumps(manifest, indent=1))
    print(f"Saved {len(manifest)} clips, skipped {skipped}.")


if __name__ == "__main__":
    main()