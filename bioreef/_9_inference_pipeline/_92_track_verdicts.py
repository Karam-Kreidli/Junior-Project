"""
Pipeline pass 2, on the stored detections only (no frames): track (step 3) -> verdict per
fish (step 5).

SU-T runs again over every box, now carrying each box's logits, so every track's history
holds the classifications made along it. Every frame from the first to the last detection
is fed, including empty ones, so the motion model sees real time.

    track_and_name(detections, models, cfg) -> (tracks, verdicts), one verdict per track
"""

from collections import defaultdict

import numpy as np

from bioreef._3_track import SUTTracker
from bioreef._5_aggregate._51_verdict import verdicts_for


def track_and_name(det, models, cfg):
    by_frame = defaultdict(list)
    for i, f in enumerate(det.frame_ids):
        by_frame[int(f)].append(i)
    tracker = SUTTracker(track_thresh=cfg.track_thresh, iou_threshold=cfg.iou_threshold,
                         max_age=cfg.max_age, min_hits=cfg.min_hits)
    if by_frame:
        for f in range(min(by_frame), max(by_frame) + 1):
            rows = by_frame.get(f, [])
            tracker.update(det.bboxes[rows], det.confidences[rows],
                           logits=det.logits[rows].astype(np.float32), frame_id=f)

    all_tracks = tracker.get_all_tracks()
    tracks = [{"track_id": t.track_id, "frames": sorted((int(f), b) for f, b, _ in t.frame_history)}
              for t in all_tracks]
    return tracks, verdicts_for(all_tracks, models.taxonomy, models.idx_to_sp, cfg)
