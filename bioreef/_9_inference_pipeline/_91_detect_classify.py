"""
Pipeline pass 1 over the video: detect (step 2) -> track (step 3) -> classify (step 4).

Every frame is detected. A motion-only SU-T pass, with the same settings as pass 2, picks
the boxes worth classifying: each confirmed track when it appears, then every
`classify_every` frames. Only those boxes go through D6a; the rest keep NaN logits, which
the verdict ignores. Due boxes from up to CLASSIFY_FRAMES frames are batched into one
classifier pass, which is what keeps the GPU busy.

    detect_and_classify(frames, models, cfg) -> Detections (every box + logits where classified)
"""

import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch

from bioreef._3_track import SUTTracker

CLASSIFY_BATCH = 64     # boxes per D6a pass (ViT-H+, bf16: comfortable on the L40S)
CLASSIFY_FRAMES = 16    # frames held in memory at most while waiting for a pass


@dataclass
class Detections:
    """Every box in the clip, one row each."""
    frame_ids: np.ndarray      # (N,)   int64
    bboxes: np.ndarray         # (N,4)  float64 [x, y, w, h]
    confidences: np.ndarray    # (N,)   float64
    logits: np.ndarray         # (N,C)  float16; NaN rows = not classified

    def __len__(self):
        return len(self.frame_ids)


@torch.no_grad()
def classify_boxes(models, frames_bgr: List[np.ndarray], bboxes_per_frame: List[np.ndarray]) -> np.ndarray:
    """Species logits for boxes from several frames in one backbone pass, rows in frame order.
    Applies the logit adjustment. -> (K, C) float16."""
    clf = models.classifier
    streams, frame_of_box = defaultdict(list), []
    for frame_bgr, bboxes in zip(frames_bgr, bboxes_per_frame):
        for bi, (x, y, w, h) in enumerate(bboxes):
            crops = models.harvester.harvest(frame_bgr, (int(x), int(y), max(int(w), 1), max(int(h), 1)))
            for name, tensor in crops.items():
                # the full-frame stream is identical for every box of a frame: crop it once
                # and map it back after the backbone (ViT is per-sample, so this is exact)
                if name != "full_frame" or bi == 0:
                    streams[name].append(tensor)
            frame_of_box.append(len(streams["full_frame"]) - 1)

    dtype = next(clf.head.parameters()).dtype        # bf16 under fast_inference
    feats = clf.backbone({k: torch.stack(v).to(models.device, dtype) for k, v in streams.items()})
    idx = torch.as_tensor(frame_of_box, device=models.device)
    cls_tok, patch_tok = feats["full_frame"]
    feats["full_frame"] = (cls_tok[idx], patch_tok[idx])
    logits = clf.head(clf.mceam(feats)["embedding"]).float().cpu().numpy()
    if models.logit_prior is not None:
        # Menon et al. 2020: a per-class shift so rare species aren't out-competed by common
        # ones. Decision rule only: the weights are untouched, tau stays tunable.
        logits = logits - models.logit_tau * np.log(models.logit_prior + 1e-12)
    return logits.astype(np.float16)


def detect_and_classify(frames: Iterable[Tuple[int, np.ndarray]], models, cfg) -> Detections:
    stride = max(1, int(cfg.classify_every))
    tracker = SUTTracker(track_thresh=cfg.track_thresh, iou_threshold=cfg.iou_threshold,
                         max_age=cfg.max_age, min_hits=cfg.min_hits) if stride > 1 else None
    last_classified: Dict[int, int] = {}
    started = False
    rows: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []   # per frame with boxes
    pending = []        # (row index, box indices, frame, boxes) waiting for a classifier pass
    secs = dict.fromkeys(("read", "detect", "track", "classify"), 0.0)

    def flush():
        if not pending:
            return
        t0 = time.perf_counter()
        lg = classify_boxes(models, [p[2] for p in pending], [p[3] for p in pending])
        k = 0
        for ri, todo, _, _ in pending:
            rows[ri][3][todo] = lg[k:k + len(todo)]
            k += len(todo)
        pending.clear()
        secs["classify"] += time.perf_counter() - t0

    t = time.perf_counter()
    for frame_id, frame in frames:
        secs["read"] += time.perf_counter() - t
        t = time.perf_counter()
        d = models.detector.predict(frame, conf=cfg.conf_threshold)
        bboxes, confs = d.xywh, d.conf
        secs["detect"] += time.perf_counter() - t

        t = time.perf_counter()
        started = started or len(bboxes) > 0     # start at the first frame with fish, like pass 2
        if tracker is not None and started:
            active = tracker.update(bboxes, confs, frame_id=frame_id)
        secs["track"] += time.perf_counter() - t
        if len(bboxes) == 0:
            t = time.perf_counter()
            continue

        if tracker is None:
            todo = np.arange(len(bboxes))
        else:
            due = [tr for tr in active if frame_id - last_classified.get(tr.track_id, -10**9) >= stride]
            for tr in due:
                last_classified[tr.track_id] = frame_id
            # tr.bbox is the exact input row the track matched this frame
            todo = np.array([int(np.flatnonzero((bboxes == tr.bbox).all(axis=1))[0]) for tr in due],
                            dtype=np.int64)

        logits = np.full((len(bboxes), models.num_classes), np.nan, dtype=np.float16)
        if len(todo):
            pending.append((len(rows), todo, frame, bboxes[todo]))
        rows.append((np.full(len(bboxes), frame_id, dtype=np.int64), bboxes, confs, logits))
        if sum(len(p[1]) for p in pending) >= CLASSIFY_BATCH or len(pending) >= CLASSIFY_FRAMES:
            flush()
        t = time.perf_counter()
    flush()

    n_boxes = sum(len(r[0]) for r in rows)
    n_done = sum(int((~np.isnan(r[3][:, 0])).sum()) for r in rows)
    print("detect+classify time: " + ", ".join(f"{k} {v:.1f}s" for k, v in secs.items())
          + f"  ({n_done} of {n_boxes} boxes classified)", flush=True)
    if not rows:
        return Detections(np.empty(0, np.int64), np.empty((0, 4)), np.empty(0),
                          np.empty((0, models.num_classes), np.float16))
    return Detections(*(np.concatenate([r[i] for r in rows]) for i in range(4)))
