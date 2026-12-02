"""
Every knob, read from config.yaml (repo root). Dataclass defaults = the deployed values, so a
script that builds a config without the file still runs the shipped system.

    InferenceConfig.from_yaml()   `inference:` section   (detector, classifier, tracker, verdicts)
    TrainingConfig.from_yaml()   `training:` section   (the D6a recipe + the benchmark split)

Unknown keys are an error: a typo would otherwise silently run with the default.
"""

from dataclasses import dataclass, field, fields
from typing import List, Optional

import yaml

DEFAULT_CONFIG_PATH = "config.yaml"


def _from_yaml(cls, path: str, section: str):
    with open(path, "r", encoding="utf-8") as f:
        data = (yaml.safe_load(f) or {}).get(section) or {}
    unknown = set(data) - {f.name for f in fields(cls)}
    if unknown:
        raise ValueError(f"{path} [{section}]: unknown keys {sorted(unknown)}")
    return cls(**data)


@dataclass
class InferenceConfig:
    device: Optional[str] = None             # None -> cuda if available
    csv_path: str = "frame_metadata.csv"     # OzFish metadata: taxonomy for the genus/family fallback

    # step 2: detector
    detector_ckpt: Optional[str] = "models/rfdetr_medium_ft1a.pth"   # None -> CFD
    detector_size: str = "medium"
    conf_threshold: float = 0.3
    fast_inference: bool = True              # CUDA only: classifier bf16, RF-DETR traced fp16, TF32

    # step 3: tracker (SU-T)
    track_thresh: float = 0.5                # conf to start a track; 0.1..this only extends one
    iou_threshold: float = 0.35              # FishIoU match threshold
    max_age: int = 30                        # frames a lost track survives
    min_hits: int = 3                        # matches before a track is reported

    # step 4: classifier
    classifier_ckpt: str = "models/d6a_stage1.pt"
    classifier_prior: Optional[str] = "models/d6a_prior.json"   # None -> no logit adjustment
    logit_tau: float = 1.0                   # logits -= tau * log(prior); 0 = raw model
    classify_every: int = 3                  # each track when it appears, then every N frames

    # step 5: verdict per fish
    species_thresh: float = 0.50
    genus_thresh: float = 0.60
    family_thresh: float = 0.0               # 0: never "unidentified", fall back to the best family

    @classmethod
    def from_yaml(cls, path: str = DEFAULT_CONFIG_PATH) -> "InferenceConfig":
        return _from_yaml(cls, path, "inference")


@dataclass
class TrainingConfig:
    # data + the benchmark split (deployment-grouped, 321 species)
    csv_path: str = "frame_metadata.csv"
    img_dir: str = ""                        # OzFish frames; crops are cut from them on the fly
    extra_img_dirs: List[str] = field(default_factory=list)
    min_samples: int = 20                    # a species needs >= 20 crops ...
    min_deployments: int = 3                 # ... in >= 3 deployments
    filter_placeholders: bool = True
    ratios: List[float] = field(default_factory=lambda: [0.70, 0.15, 0.15])
    split_seed: int = 0
    strict_images: bool = True               # a missing frame is an error, not a smaller benchmark
    group_column: Optional[str] = None       # CSV column kept on one side of the split (site, video);
                                             # None = OzFish deployment, read from file_name

    # model
    backbone: str = "dinov3_huge"            # ViT-H+/16 (gated on HuggingFace: set HF_TOKEN)
    context_levels: int = 3
    attention_depth: int = 1
    unfreeze_blocks: int = -1                # -1 = full fine-tune
    probe: str = "mlp"                       # only used when context_levels = 0

    # loss: HSLM = species CE + genus/family terms; false = plain CE (datasets without genus/family)
    hslm: bool = True
    family_weight: float = 3.0
    genus_weight: float = 2.0
    species_weight: float = 1.0

    # schedule
    epochs: int = 60
    warmup_epochs: int = 3
    batch_size: int = 8
    lr: float = 2.5e-6
    augment: bool = True
    seed: int = 1
    num_workers: int = 8
    device: Optional[str] = None
    out_dir: str = "runs/classifier"

    def __post_init__(self):
        if len(self.ratios) != 3 or abs(sum(self.ratios) - 1) > 1e-6 or min(self.ratios) <= 0:
            raise ValueError(f"ratios must be 3 positive numbers summing to 1, got {self.ratios}")
        if not 0 <= self.warmup_epochs < self.epochs:
            raise ValueError(f"need 0 <= warmup_epochs ({self.warmup_epochs}) < epochs ({self.epochs})")
        if self.context_levels not in (0, 1, 3) or self.attention_depth < 1:
            raise ValueError("context_levels must be 0, 1 or 3 and attention_depth >= 1")

    @classmethod
    def from_yaml(cls, path: str = DEFAULT_CONFIG_PATH, dataset: Optional[str] = None) -> "TrainingConfig":
        """`training:` from config.yaml; a dataset file's `training:` keys override it, so every
        dataset trains the same architecture and recipe and differs only in its data settings."""
        cfg = _from_yaml(cls, path, "training")
        if dataset:
            over = _from_yaml(cls, dataset, "training")
            with open(dataset, "r", encoding="utf-8") as f:
                keys = (yaml.safe_load(f) or {}).get("training") or {}
            cfg = cls(**{**cfg.__dict__, **{k: getattr(over, k) for k in keys}})
        return cfg
