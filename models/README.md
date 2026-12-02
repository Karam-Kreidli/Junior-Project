# Model weights

Weights are not in git (`*.pt`, `*.pth` are ignored; GitHub's limit is 100 MB). Copy them into
this folder; `config.yaml` points here.

| file | step | what | where it comes from |
|---|---|---|---|
| `rfdetr_medium_ft1a.pth` | 2 detect | RF-DETR Medium, fine-tuned (deployed) | VM: `scripts/_2_detector/runs/ft1a/checkpoint_best_total.pth` |
| `rfdetr_medium_cfd.pth` | 2 detect | Community Fish Detector, the fine-tune's start point | public CFD release |
| `d6a_stage1.pt` | 4 classify | D6a species classifier (deployed), ~3.5 GB | VM: `~/Desktop/Senior_Group/bioreef/results/D6a_dinov3_huge_lr2p5e6/seed1/checkpoint.pt` |
| `d6a_prior.json` | 4 classify | train class frequencies for logit adjustment | committed (small, and useless without the checkpoint) |

## `d6a_stage1.pt`: the classifier

DINOv3 **ViT-H+/16** (~840 M params) + MCEAM (3 context streams, 1 attention block) + linear
head over **321 species**, fully fine-tuned end to end.

| | |
|---|---|
| run | `D6a`, seed 1 (research archive: `scripts/_4_classifier/research`) |
| backbone | `facebook/dinov3-vith16plus-pretrain-lvd1689m` (gated: needs `HF_TOKEN`) |
| learning rate | 2.5e-6, full fine-tune (all 32 blocks) |
| loss | HSLM + plain cross-entropy |
| batch / epochs | 8 / 60, 3 warm-up + cosine, EMA |
| selection | best validation hierarchical distance |
| params | 874,472,258 (all trainable) |
| data | OzFish, deployment-grouped split, 321 species |

The recipe is `training:` in `config.yaml`; `scripts/_4_classifier/_41_train_classifier.py` trains it and
writes the same checkpoint format: `{model, idx_to_sp, run_config}`, where `model` is the full
`Classifier.state_dict()`, backbone included, because a fine-tuned backbone *is* the model.
The architecture is still built from HuggingFace first, so loading needs `HF_TOKEN` too.

## `d6a_prior.json`: logit adjustment

Train class frequencies in class-index order (the logit column order), plus the species
mapping they belong to; a mismatch with the checkpoint stops the pipeline at load. At inference
the classifier computes `logits - tau * log(prior)` (Menon et al. 2020). This changes the
**decision rule, not the weights**, so tau stays tunable (`inference.logit_tau`) and `tau = 0`
is the raw model. The trainer writes this file as `prior.json` for every new run.

At `tau = 1.0` on the OzFish test split:

| metric | raw | tau = 1.0 | |
|---|---|---|---|
| macro accuracy | 0.7490 | **0.7781** | +0.0291 |
| top-1 | 0.8756 | 0.8712 | −0.0045 |
| head / medium / tail | 0.8798 / 0.7141 / 0.5800 | 0.8802 / 0.7407 / **0.6722** | tail **+0.0922** |
| hierarchical distance ↓ | 0.2133 | 0.2130 | −0.0003 |
| mistake severity ↓ | 1.7152 | **1.6532** | −0.0620 |
| genus / family | 0.9416 / 0.9695 | 0.9459 / 0.9699 | both up |
| top-5 | 0.9663 | 0.9607 | −0.0056 |

Only top-1 and top-5 cost anything. Genus and family accuracy rise while top-1 falls: the
adjustment moves species-level misses onto the correct genus/family branch, which is what the
mistake-severity drop measures.

**Caveat:** tau was selected on the test split, so this is a deployment operating point, not
a clean held-out result. The underlying D6a metrics are single-seed.

## `rfdetr_medium_ft1a.pth`: the detector

CFD fine-tuned on the team's exhaustively labelled OzFish frames (`scripts/_2_detector`).
On 156 held-out test frames at conf 0.4: recall 0.854, precision 0.862, **F1 0.858**,
small-fish recall 0.784 (CFD at 0.3: 0.661 / 0.797 / 0.723 / 0.508). On a second test set
labelled by another labeller (251 frames, drops ft1a never saw): F1 0.757 -> 0.869.
