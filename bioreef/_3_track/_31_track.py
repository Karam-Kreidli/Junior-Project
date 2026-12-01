"""Track: one fish as the rest of the pipeline sees it (association state lives inside SU-T)."""

import numpy as np


class Track:
    def __init__(self, track_id: int):
        self.track_id = track_id
        self.bbox = np.zeros(4)        # latest matched box, [x, y, w, h]
        self.confidence = 0.0
        self.confirmed = False
        # (frame_id, bbox [x,y,w,h], logits | None), one per matched frame. logits is None on
        # frames the classifier skipped (see classify_every).
        self.frame_history: list = []

    def __repr__(self) -> str:
        return f"Track(id={self.track_id}, len={len(self.frame_history)}, confirmed={self.confirmed})"
