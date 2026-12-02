"""
Step 4 training: the D6a recipe on one GPU (run by scripts/_4_classifier/_41_train_classifier.py).

    deployment-grouped split -> Classifier (DINOv3 ViT-H+ + MCEAM, full fine-tune)
    -> AdamW (weight decay 0.01), linear warm-up then cosine, AMP, EMA 0.999 of the weights
    -> HSLM loss (cross-entropy + genus/family terms)
    -> each epoch: score val on the EMA weights; keep the epoch with the lowest mean HD
    -> score the held-out test split once with those weights

Ported from the research repo's single-GPU loop (scripts/_4_classifier/research), cut to
the one recipe that shipped.
"""

import random

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from bioreef._1_preprocess._12_taxonomy import get_taxonomy_tree, has_taxonomy, taxonomy_maps
from bioreef._1_preprocess._13_split import split_from_config
from bioreef._1_preprocess._16_dataset import FishCropDataset
from bioreef._4_classify._43_classifier import Classifier, ModelConfig
from bioreef._4_classify._44_hslm_loss import HSLMLoss
from bioreef._4_classify._45_metrics import evaluate_classification

WEIGHT_DECAY = 0.01
EMA_DECAY = 0.999


def set_seed(seed: int):
    """Python, NumPy (augmentation draws from it) and torch (MCEAM/head init)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


class EMA:
    """Exponential moving average of the trainable weights; val and the saved model use it."""

    def __init__(self, module, decay=EMA_DECAY):
        self.decay = decay
        self.shadow = {n: p.data.detach().clone() for n, p in module.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, module):
        for n, p in module.named_parameters():
            if n in self.shadow:
                self.shadow[n].mul_(self.decay).add_(p.data, alpha=1.0 - self.decay)

    @torch.no_grad()
    def swap(self, module):
        """Swap the live weights and the EMA shadow (call again to swap back)."""
        for n, p in module.named_parameters():
            if n in self.shadow:
                tmp = p.data.clone()
                p.data.copy_(self.shadow[n])
                self.shadow[n].copy_(tmp)


def build_model(cfg, num_classes: int) -> Classifier:
    return Classifier(ModelConfig(backbone=cfg.backbone, context_levels=cfg.context_levels,
                                  attention_depth=cfg.attention_depth,
                                  unfreeze_blocks=cfg.unfreeze_blocks, probe=cfg.probe), num_classes)


@torch.no_grad()
def evaluate(model, dl, device, num_classes, idx_to_sp, tree, sp_counts):
    model.eval()
    preds, targets, scores = [], [], []
    for batch in dl:
        streams = {k: v.to(device) for k, v in batch["streams"].items()}
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(streams)
        prob = torch.softmax(logits, dim=1).float().cpu().numpy()
        scores.append(prob)
        preds.extend(prob.argmax(1).tolist())
        targets.extend(batch["label"].tolist())
    return evaluate_classification(np.array(preds), np.array(targets), np.vstack(scores),
                                   num_classes, idx_to_sp, tree, sp_counts)


def train(cfg, device, log=print) -> dict:
    """Train + select + test. Returns test/val metrics, the best (EMA) model, idx_to_sp and
    the train class counts (the logit prior)."""
    train_s, val_s, test_s, num_classes, idx_to_sp, sp_counts = split_from_config(cfg)
    tree = get_taxonomy_tree(cfg.csv_path)
    log(f"[data] {num_classes} species | train {len(train_s)} val {len(val_s)} test {len(test_s)}")

    def loader(samples, is_train):
        return DataLoader(FishCropDataset(samples, is_train=is_train and cfg.augment),
                          batch_size=cfg.batch_size, shuffle=is_train,
                          num_workers=cfg.num_workers, pin_memory=True)
    train_dl, val_dl, test_dl = loader(train_s, True), loader(val_s, False), loader(test_s, False)

    model = build_model(cfg, num_classes).to(device)
    if cfg.hslm:
        if not has_taxonomy(cfg.csv_path):
            raise ValueError(f"{cfg.csv_path} has no genus/family columns: set hslm: false")
        s2g, s2f, _, _ = taxonomy_maps(idx_to_sp, tree)
        criterion = HSLMLoss(s2g, s2f, cfg.family_weight, cfg.genus_weight, cfg.species_weight).to(device)
    else:
        criterion = torch.nn.CrossEntropyLoss()
    optimizer = optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=cfg.lr, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs - cfg.warmup_epochs)
    if cfg.warmup_epochs:
        warm = optim.lr_scheduler.LinearLR(optimizer, 1e-2, 1.0, cfg.warmup_epochs)
        scheduler = optim.lr_scheduler.SequentialLR(optimizer, [warm, scheduler], [cfg.warmup_epochs])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    ema = EMA(model)
    best_hd, best_val, best_epoch, best_state = float("inf"), None, 0, None

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        if cfg.unfreeze_blocks == 0:
            model.backbone.eval()          # a frozen backbone stays in eval mode
        for batch in tqdm(train_dl, desc=f"epoch {epoch}/{cfg.epochs}"):
            streams = {k: v.to(device) for k, v in batch["streams"].items()}
            labels = batch["label"].to(device)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                loss = criterion(model(streams), labels)
            if not torch.isfinite(loss):
                # an unguarded step would corrupt the weights, the EMA and the saved model
                raise RuntimeError(f"non-finite loss ({loss.item()}) at epoch {epoch}: lower the lr")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            ema.update(model)
        scheduler.step()

        ema.swap(model)
        val = evaluate(model, val_dl, device, num_classes, idx_to_sp, tree, sp_counts)
        log(f"[val ep{epoch:02d}] macroAcc {val['macro_accuracy']:.4f} HD {val['mean_hd']:.4f} "
            f"top1 {val['top1_accuracy']:.4f}")
        if val["mean_hd"] < best_hd - 1e-4:
            best_hd, best_val, best_epoch = val["mean_hd"], val, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        ema.swap(model)

    if best_state is None:
        raise RuntimeError("no epoch had a finite validation HD: model selection failed")
    model.load_state_dict(best_state)
    test = evaluate(model, test_dl, device, num_classes, idx_to_sp, tree, sp_counts)
    return dict(test=test, val_best=best_val, best_epoch=best_epoch, model=model,
                idx_to_sp=idx_to_sp, sp_counts=sp_counts, num_classes=num_classes)
