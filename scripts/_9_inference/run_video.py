"""
Run the deployed pipeline on one video and render what it reports (no demo-only logic):

    load_models -> run_video (detect, track, classify each fish every classify_every frames,
    one verdict per fish, MaxN) -> draw boxes, IDs and verdicts -> H.264 mp4

Each fish is labelled with its verdict over the whole clip: species, or genus/family when
the evidence is weaker. Settings come from config.yaml (`inference:`).

Writes to --out_dir:
    annotated.mp4   the annotated video
    fish.json       one verdict per fish (track)
    summary.json    per-species MaxN + richness / Shannon / Simpson
    annotations.zip every fish's full track: CSV, JSON and CVAT XML (annotations.py)
    keyframes/*.png a few stills

    python scripts/_9_inference/run_video.py --video clip.mp4 --out_dir out
"""

import argparse
import colorsys
import functools
import json
import os
import shutil
import subprocess
import sys
from collections import defaultdict

import cv2

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)
from bioreef._1_preprocess._11_frames import VideoFrames  # noqa: E402
from bioreef._9_inference_pipeline._93_run import run_video  # noqa: E402
from bioreef._9_inference_pipeline.models import load_models  # noqa: E402
from bioreef.config import InferenceConfig  # noqa: E402
from annotations import write_zip  # noqa: E402


def color_for_id(track_id: int):
    """Deterministic vivid BGR color per track (golden-ratio hue)."""
    r, g, b = colorsys.hsv_to_rgb((track_id * 0.61803398875) % 1.0, 0.85, 0.95)
    return int(b * 255), int(g * 255), int(r * 255)


def label_for(v):
    """Verdict -> on-screen label. A genus/family is never shown as if it were a species."""
    if v is None or v["level"] == "unidentified":     # only a track never classified (too brief)
        return "fish (not classified)"
    name = {"species": v["name"], "genus": f"Genus: {v['name']}",
            "family": f"Family: {v['name']}"}[v["level"]]
    return f"{name} {v['confidence']:.0%}"


def draw(frame, boxes, labels, frame_idx, n_fish):
    out = frame.copy()
    for tid, (x, y, w, h) in boxes:
        x, y, w, h = int(x), int(y), int(w), int(h)
        color = color_for_id(tid)
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 3)
        text = f"#{tid} {labels[tid]}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        ty = max(y - 8, th + 8)
        cv2.rectangle(out, (x, ty - th - 8), (x + tw + 8, ty + 4), color, -1)
        cv2.putText(out, text, (x + 4, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
    hud = f"BioReef.ai  |  frame {frame_idx}  |  fish in view: {len(boxes)}  |  fish tracked: {n_fish}"
    cv2.rectangle(out, (0, 0), (out.shape[1], 44), (0, 0, 0), -1)
    cv2.putText(out, hud, (12, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return out


@functools.lru_cache(maxsize=1)
def _h264_args():
    """NVENC (GPU) when this ffmpeg build and the driver support it, else x264."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found: conda install -c conda-forge ffmpeg")
    probe = subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                            "color=s=256x256:d=0.1", "-c:v", "h264_nvenc", "-f", "null", "-"],
                           capture_output=True)
    enc = (["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "26"] if probe.returncode == 0
           else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "26"])
    print(f"Encoder: {enc[1]}")
    return ffmpeg, enc


def open_h264_writer(path, w, h, fps):
    """Pipe raw BGR frames straight into a browser-playable H.264 mp4 (one encode)."""
    ffmpeg, enc = _h264_args()
    return subprocess.Popen(
        [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{w}x{h}", "-r", f"{fps}", "-i", "-",
         "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", *enc, "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", path],
        stdin=subprocess.PIPE)


def process_video(video, out_dir, models, cfg, keyframe_every=30, progress=None):
    """Pipeline + render. Shared by this CLI and the dashboard worker. progress(fraction) runs
    0 -> 0.9 over the pipeline and 0.9 -> 0.95 over rendering.
    Returns (summary, verdicts, tracks, annotated_video_path, annotations_zip_path)."""
    os.makedirs(os.path.join(out_dir, "keyframes"), exist_ok=True)
    r = run_video(video, models, cfg, progress=(lambda f: progress(0.9 * f)) if progress else None)
    by_id = {v["track_id"]: v for v in r.verdicts}
    labels = {t["track_id"]: label_for(by_id.get(t["track_id"])) for t in r.tracks}
    boxes_at = defaultdict(list)
    for t in r.tracks:
        for f, b in t["frames"]:
            boxes_at[f].append((t["track_id"], b))

    out_path = os.path.join(out_dir, "annotated.mp4")
    src = VideoFrames(video)
    writer, seen, n_frames = None, set(), 0
    for f, frame in src:
        n_frames = f + 1
        if writer is None:
            writer = open_h264_writer(out_path, frame.shape[1], frame.shape[0], r.fps)
        if progress and f % 100 == 0:
            progress(0.9 + 0.05 * f / max(len(src), 1))
        seen.update(tid for tid, _ in boxes_at[f])
        img = draw(frame, boxes_at[f], labels, f, len(seen))
        writer.stdin.write(img.tobytes())
        if f % keyframe_every == 0 and boxes_at[f]:
            cv2.imwrite(os.path.join(out_dir, "keyframes", f"frame_{f:06d}.png"), img)
    writer.stdin.close()
    if writer.wait() != 0:
        raise RuntimeError("ffmpeg failed to encode the annotated video")

    summary = {"video": os.path.basename(video), **r.summary}
    json.dump(r.verdicts, open(os.path.join(out_dir, "fish.json"), "w"), indent=2)
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=2)
    h, w = frame.shape[:2]
    zip_path = write_zip(os.path.join(out_dir, "annotations.zip"), r.tracks, r.verdicts,
                         os.path.basename(video), r.fps, n_frames, w, h)
    return summary, r.verdicts, r.tracks, out_path, zip_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out_dir", default="out")
    ap.add_argument("--config", default=os.path.join(REPO, "config.yaml"))
    ap.add_argument("--keyframe_every", type=int, default=30)
    a = ap.parse_args()
    video, out_dir, config = map(os.path.abspath, (a.video, a.out_dir, a.config))
    os.chdir(REPO)                       # config.yaml paths are relative to the repo root
    cfg = InferenceConfig.from_yaml(config)
    models = load_models(cfg)
    summary, _, _, out_path, zip_path = process_video(video, out_dir, models, cfg, a.keyframe_every)
    print(json.dumps(summary, indent=2))
    print(f"Video -> {out_path}")
    print(f"Tracks -> {zip_path}")


if __name__ == "__main__":
    main()
