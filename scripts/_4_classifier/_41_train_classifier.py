"""
Step 4.1: train the species classifier (the D6a recipe in config.yaml `training:`).

    HF_TOKEN=... python scripts/_4_classifier/_41_train_classifier.py            # OzFish (config.yaml), L40S VM, ~days
    python scripts/_4_classifier/_41_train_classifier.py --dataset scripts/_4_classifier/datasets/my_data.yaml
    python scripts/_4_classifier/_41_train_classifier.py --epochs 1               # smoke run

A dataset file overrides only the data settings (see datasets/example.yaml); the model, loss
and schedule stay the D6a recipe, so results are comparable across datasets.

Writes to training.out_dir:
    checkpoint.pt   {"model", "idx_to_sp", "run_config"}: what inference.classifier_ckpt loads
    prior.json      train class frequencies: what inference.classifier_prior loads
    metrics.json    test + best-val metric panel, best epoch, config, git revision

D6a itself (models/d6a_stage1.pt) came from this recipe at seed 1 in the research repo, whose
training loop this is: test top-1 0.8756, macro 0.7490, mean HD 0.2133 (models/README.md).
"""

import argparse
import json
import os
import subprocess
import sys
from dataclasses import asdict, replace

import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)
from bioreef._4_classify._46_training_pipeline import set_seed, train  # noqa: E402
from bioreef.config import TrainingConfig  # noqa: E402


def git_revision():
    try:
        rev = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO, text=True).strip()
        return rev + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(REPO, "config.yaml"))
    ap.add_argument("--dataset", help="dataset yaml whose training: keys override config.yaml")
    ap.add_argument("--epochs", type=int, help="override (smoke runs)")
    a = ap.parse_args()
    cfg = TrainingConfig.from_yaml(a.config, a.dataset)
    if a.epochs:
        cfg = replace(cfg, epochs=a.epochs, warmup_epochs=min(cfg.warmup_epochs, a.epochs - 1))
    if not cfg.img_dir:
        sys.exit("set training.img_dir in config.yaml (the OzFish frames)")
    device = torch.device(cfg.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    os.makedirs(cfg.out_dir, exist_ok=True)

    set_seed(cfg.seed)
    r = train(cfg, device)

    run_config = asdict(cfg)
    torch.save({"model": r["model"].state_dict(), "idx_to_sp": r["idx_to_sp"], "run_config": run_config},
               os.path.join(cfg.out_dir, "checkpoint.pt"))
    counts = r["sp_counts"]
    with open(os.path.join(cfg.out_dir, "prior.json"), "w", encoding="utf-8") as f:
        json.dump({"num_classes": r["num_classes"],
                   "note": "Train class frequencies in class-index order (= logit column order). "
                           "The pipeline applies logits - tau * log(prior).",
                   "prior": [c / sum(counts) for c in counts],
                   "idx_to_sp": {str(i): s for i, s in sorted(r["idx_to_sp"].items())}}, f, indent=2)
    with open(os.path.join(cfg.out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"test": r["test"], "val_best": r["val_best"], "best_epoch": r["best_epoch"],
                   "num_classes": r["num_classes"], "config": run_config, "code_revision": git_revision()},
                  f, indent=2)
    t = r["test"]
    print(f"[done] test macroAcc {t['macro_accuracy']:.4f} | HD {t['mean_hd']:.4f} | "
          f"top1 {t['top1_accuracy']:.4f} -> {cfg.out_dir}")


if __name__ == "__main__":
    main()
