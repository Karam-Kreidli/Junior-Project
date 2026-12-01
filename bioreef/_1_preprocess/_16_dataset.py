"""Training dataset: read the frame -> 4-stream context crops -> augment (train only) -> normalize.

Crops are taken from the clean frame with the box, then augmented: augmenting the frame first
would move the fish out of its (unchanged) box on flips and rotations."""

import os
import sys

import cv2
from torch.utils.data import Dataset

from bioreef._1_preprocess._14_context import ContextHarvester
from bioreef._1_preprocess._15_augmentation import MarineAugmentor


def safe_imread(path: str):
    """cv2.imread without libjpeg/libpng stderr spam on damaged frames."""
    fd = sys.stderr.fileno()
    saved = os.dup(fd)
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, fd)
    os.close(devnull)
    try:
        return cv2.imread(path, cv2.IMREAD_COLOR)
    finally:
        os.dup2(saved, fd)
        os.close(saved)


class FishCropDataset(Dataset):
    def __init__(self, samples, is_train=True):
        self.samples = samples
        self.harvester = ContextHarvester()
        self.augmentor = MarineAugmentor(enabled=is_train)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        frame = safe_imread(s["img_path"])
        if frame is None:
            # Never substitute a blank frame: in val/test the model would be scored on it.
            raise RuntimeError(f"failed to decode image: {s['img_path']} (species={s['species']}). "
                               "The file is likely truncated or corrupt; repair or remove it.")
        crops = self.harvester.harvest_uint8(frame, s["bbox"])
        crops = self.augmentor.transform_streams(crops)   # no-op when is_train=False
        return {"streams": self.harvester.normalize_streams(crops), "label": s["class_idx"]}
