"""Step 2: detect fish in each frame (RF-DETR, fine-tuned ft1a)."""

from ._21_detector import Detections, RFDETRDetector, build_detector

__all__ = ["Detections", "RFDETRDetector", "build_detector"]
