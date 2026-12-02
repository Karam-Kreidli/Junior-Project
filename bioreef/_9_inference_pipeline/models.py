"""
Load every model the pipeline needs, once: detector, classifier (+ logit prior), context
cropper and the taxonomy maps for the per-fish verdict.

The classifier checkpoint is the training script's format: {"model": Classifier.state_dict()
(backbone included: a fine-tuned backbone IS the model), "idx_to_sp", "run_config"}.
"""

import json
import logging
import os
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import torch

from bioreef._1_preprocess._12_taxonomy import get_taxonomy_tree, taxonomy_maps
from bioreef._1_preprocess._14_context import ContextHarvester
from bioreef._2_detect import build_detector
from bioreef._4_classify._43_classifier import Classifier, ModelConfig

logger = logging.getLogger(__name__)


@dataclass
class Models:
    device: torch.device
    detector: object
    classifier: Classifier
    harvester: ContextHarvester
    idx_to_sp: Dict[int, str]
    taxonomy: tuple                          # (species_to_genus, species_to_family, genus_names, family_names)
    logit_prior: Optional[np.ndarray] = None # train class frequencies, class-index order
    logit_tau: float = 0.0

    @property
    def num_classes(self) -> int:
        return len(self.idx_to_sp)


def load_logit_prior(path: Optional[str], tau: float, idx_to_sp: Dict[int, str]):
    """Post-hoc logit adjustment (Menon et al. 2020): Stage 4 subtracts tau * log(prior) from
    the raw logits, lifting rare species without retraining. Returns (prior, tau); (None, 0)
    when off. The prior's class order is the whole correctness condition, so its length and
    species mapping must match the checkpoint exactly."""
    if not path or not tau:
        return None, 0.0
    with open(path, "r", encoding="utf-8") as fh:
        blob = json.load(fh)
    prior = np.asarray(blob["prior"], dtype=np.float64)
    stored = {int(k): v for k, v in blob.get("idx_to_sp", {}).items()}
    if len(prior) != len(idx_to_sp) or (stored and stored != idx_to_sp):
        raise ValueError(f"{path} was not exported for this checkpoint (class count or order differs)")
    if prior.min() <= 0:
        raise ValueError(f"{path}: every class needs training examples for log(prior)")
    logger.info("logit adjustment on: tau=%.3g", tau)
    return prior / prior.sum(), float(tau)


def load_models(cfg) -> Models:
    device = torch.device(cfg.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    detector = build_detector(cfg.detector_ckpt, model_size=cfg.detector_size)

    ckpt = torch.load(cfg.classifier_ckpt, map_location=device, weights_only=False)
    state, rc = ckpt["model"], ckpt.get("run_config") or {}
    idx_to_sp = {int(k): v for k, v in ckpt["idx_to_sp"].items()}
    num_classes = state["head.weight"].shape[0]     # from the weights, never a stored field
    if len(idx_to_sp) != num_classes:
        raise ValueError(f"{cfg.classifier_ckpt}: idx_to_sp has {len(idx_to_sp)} species, head has {num_classes}")
    mcfg = ModelConfig(backbone=rc.get("backbone", "dinov3_huge"),
                       context_levels=rc.get("context_levels", 3),
                       attention_depth=rc.get("attention_depth", 1),
                       unfreeze_blocks=0,      # inference only: same parameter names, no unfreeze
                       probe=rc.get("probe", "mlp"))
    if mcfg.context_levels == 0:
        raise ValueError("the pipeline needs the multi-context (MCEAM) classifier")
    clf = Classifier(mcfg, num_classes).to(device)
    clf.load_state_dict(state)                  # strict: a mismatch must not pass silently
    clf.eval()
    logger.info("classifier %s: %s, %d species", cfg.classifier_ckpt, mcfg.backbone, num_classes)

    if cfg.fast_inference and device.type == "cuda":
        # prediction-neutral to within rounding (checked on D6a, metrics.md)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        clf.to(torch.bfloat16)
        try:
            detector._model.optimize_for_inference(dtype=torch.float16)
        except Exception as e:     # older rfdetr / trace failure: run unoptimized
            logger.warning("RF-DETR optimize_for_inference failed (%s); running unoptimized", e)

    prior, tau = load_logit_prior(cfg.classifier_prior, cfg.logit_tau, idx_to_sp)
    taxonomy = taxonomy_maps(idx_to_sp, get_taxonomy_tree(cfg.csv_path))
    return Models(device=device, detector=detector, classifier=clf, harvester=ContextHarvester(),
                  idx_to_sp=idx_to_sp, taxonomy=taxonomy, logit_prior=prior, logit_tau=tau)
