"""Step 3.2: run the detector once over every labelled clip and cache all its boxes, so every
tracker setting is scored on identical detections without decoding video again. Cached at a low
conf (0.05) so the sweep can try any detection floor.

    python _32_detect_cache.py                                                       # CFD -> cache/
    python _32_detect_cache.py --weights ../../models/rfdetr_medium_ft1a.pth --cache cache_ft1a
Writes <cache>/<species>__<clip>.npz: dets = object array, per frame (K,5) [x1,y1,x2,y2,conf].
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CLIPS = REPO / "data" / "results" / "stage3_clips"      # the labelled clips, <Species>/<rank>__<clip>.mp4
LABELS = HERE / "labels" / "tracks.csv"
CFD = REPO / "models" / "rfdetr_medium_cfd.pth"
sys.path.insert(0, str(REPO))
from bioreef._2_detect import build_detector  # noqa: E402


def cache_path(rel_path, cache="cache"):
    return HERE / cache / (Path(rel_path).with_suffix("").as_posix().replace("/", "__") + ".npz")


def cache_clip(det, rel_path, cache="cache", conf=0.05):
    """Detect every frame of <CLIPS>/<rel_path> once (skips if already cached)."""
    dst = cache_path(rel_path, cache)
    if dst.exists():
        return dst
    dst.parent.mkdir(exist_ok=True)
    cap = cv2.VideoCapture(str(CLIPS / rel_path), cv2.CAP_FFMPEG)
    frames = []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        d = det.predict(img, conf=conf)
        frames.append(np.hstack([d.xyxy, d.conf[:, None]]).astype(np.float32))
    cap.release()
    arr = np.empty(len(frames), dtype=object)
    arr[:] = frames
    np.savez(dst, dets=arr)
    return dst


def main():
    global CLIPS
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", help=f"labelled clips folder (default {CLIPS})")
    ap.add_argument("--labels", default=str(LABELS))
    ap.add_argument("--weights", help="detector weights (default: CFD)")
    ap.add_argument("--cache", default="cache", help="cache folder name, one per detector")
    ap.add_argument("--conf", type=float, default=0.05)
    args = ap.parse_args()
    if args.clips:
        CLIPS = Path(args.clips).expanduser()

    paths = sorted({r["path"] for r in csv.DictReader(open(args.labels, newline=""))})
    det = build_detector(str(args.weights or CFD))
    for i, rel in enumerate(paths, 1):
        cache_clip(det, rel, args.cache, args.conf)
        if i % 25 == 0:
            print(f"{i}/{len(paths)}", flush=True)


if __name__ == "__main__":
    main()
