"""
Step 2: the fish detector. RF-DETR Medium, single class `fish`.

Deployed weights: ft1a, the Community Fish Detector (CFD) fine-tuned on the team's
exhaustively labelled OzFish frames (scripts/_2_detector). Test F1 0.723 -> 0.858.

    det = build_detector("models/rfdetr_medium_ft1a.pth")
    d = det.predict(frame_bgr, conf=0.3)      # d.xyxy (K,4), d.conf (K,), d.xywh
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

CFD_WEIGHTS = "models/rfdetr_medium_cfd.pth"   # the pre-trained start point; None -> this


@dataclass
class Detections:
    """One frame: xyxy (K,4) pixel corners, conf (K,) in [0,1]."""
    xyxy: np.ndarray
    conf: np.ndarray

    def __len__(self) -> int:
        return len(self.xyxy)

    @property
    def xywh(self) -> np.ndarray:
        out = self.xyxy.copy()
        out[:, 2:] -= out[:, :2]
        return out


class RFDETRDetector:
    def __init__(self, weights: str, model_size: str = "medium", resolution: Optional[int] = None):
        from rfdetr import RFDETRMedium, RFDETRNano, RFDETRSmall
        sizes = {"medium": RFDETRMedium, "small": RFDETRSmall, "nano": RFDETRNano}
        if model_size not in sizes:
            raise ValueError(f"model_size must be one of {sorted(sizes)}; got {model_size!r}")
        resolution = resolution or (640 if model_size == "nano" else 1024)
        self._model = sizes[model_size](pretrain_weights=weights, resolution=resolution)

    def predict(self, frame_bgr: np.ndarray, conf: float = 0.05) -> Detections:
        from PIL import Image
        dets = self._model.predict(Image.fromarray(frame_bgr[:, :, ::-1]), threshold=conf)
        xyxy = np.asarray(dets.xyxy, dtype=np.float64).reshape(-1, 4)
        c = (np.asarray(dets.confidence, dtype=np.float64) if dets.confidence is not None
             else np.ones(len(xyxy)))
        return Detections(xyxy=xyxy, conf=c)


def build_detector(weights: Optional[str] = None, model_size: str = "medium",
                   resolution: Optional[int] = None) -> RFDETRDetector:
    return RFDETRDetector(weights or CFD_WEIGHTS, model_size=model_size, resolution=resolution)
