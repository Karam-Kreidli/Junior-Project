# BioReef.ai

Fish survey video in, species counts out. BioReef.ai finds every fish in a BRUVS
(baited remote underwater video) clip, follows each one through the frames, names its species
(or its genus or family when the evidence is weaker) and reports MaxN, species richness and
diversity per video. It is trained and evaluated on OzFish (AIMS, 321 species).

```
video ─▶ 1 frames ─▶ 2 detect ─▶ 3 track ─▶ 4 classify ─▶ 5 verdict per fish ─▶ MaxN, richness,
                     RF-DETR     SU-T       D6a: DINOv3      species / genus /      Shannon, Simpson
                     (ft1a)                 ViT-H+ + MCEAM   family fallback
```

| step | model | result (held-out OzFish) |
|---|---|---|
| 2 detect | RF-DETR Medium, CFD fine-tuned on team labels (ft1a) | F1 0.723 → **0.858**, small fish recall 0.508 → 0.784 |
| 3 track | SU-T, motion only, settings swept on 953 labelled fish | main-ID share **0.732** on the test half |
| 4 classify | D6a, 321 species, logit adjustment tau 1.0 | top-1 **0.871**, macro 0.778, tail 0.672 |
| whole pipeline | anchor test: expert's fish at frame 60, 2,490 fish in 1,897 clips | 75% detected, 74% tracked, **91%** of tracked fish named right, species-level verdicts 94% precise |

## Layout

Everything is numbered in the order the data flows. `bioreef/` is the library, `scripts/`
holds the steps you run, with the same numbers. There are two pipelines:

| | library | run it with | config |
|---|---|---|---|
| **training** (classifier) | `bioreef/_4_classify/_46_training_pipeline.py` | `scripts/_4_classifier/_41_train_classifier.py` | `training:` |
| **inference** (video in, counts out) | `bioreef/_9_inference_pipeline/` | `scripts/_9_inference/run_video.py`, `worker.py` | `inference:` |

The detector has its own training scripts (`scripts/_2_detector/_26_train_detector.py`); the
tracker has no weights, only settings swept in `scripts/_3_tracker`.

```
bioreef/
  _1_preprocess/  _11_frames  _12_taxonomy  _13_split  _14_context  _15_augmentation  _16_dataset
  _2_detect/      _21_detector
  _3_track/       _31_track  _32_sut_tracker  sut/
  _4_classify/    _41_backbone  _42_mceam  _43_classifier  _44_hslm_loss  _45_metrics
                  _46_training_pipeline         <- TRAINING
  _5_aggregate/   _51_verdict  _52_counts
  _9_inference_pipeline/                        <- INFERENCE
                  _91_detect_classify  _92_track_verdicts  _93_run  models
  config.py       InferenceConfig + TrainingConfig, read from config.yaml
scripts/
  _1_data/        clip index for the OzFish videos
  _2_detector/    _21 select frames → _22 pre-label → _23 drop crowded → _24 upload to CVAT
                  → (team labels) → _25 build dataset → _26 train → _27 evaluate → _28 second test set
  _3_tracker/     _31 collect labels → _32 cache detections → _33 score → _34 sweep settings
  _4_classifier/  _41_train_classifier (TRAINING); datasets/; research/ = every run that led to D6a
  _5_end_to_end/  _51 anchor test → _52 frame-60 diagnostic (scores the inference pipeline)
  _9_inference/   run_video (annotated mp4 + JSON), worker (website queue)  (INFERENCE)
config.yaml       inference: and training: settings
models/           weights (not in git, see models/README.md)
```

## Setup

```bash
pip install -r requirements.txt          # plus ffmpeg on PATH for annotated videos
export HF_TOKEN=...                      # DINOv3 is gated on HuggingFace
```

Copy the weights into `models/` (`models/README.md` says where each comes from). The OzFish
frames, the AIMS clips and the weights are not in git; the AIMS clips are private.

## Start to finish

**1. Data.** `frame_metadata.csv` (repo root) lists every annotated fish in the OzFish
frames: box, family, genus, species. The AIMS clips are 120-frame videos around annotated
frames (`scripts/_1_data/README.md`). The class key is the full binomial; 321 species have
≥ 20 crops in ≥ 3 deployments, and the split keeps each deployment on one side
(`bioreef/_1_preprocess/_13_split.py`).

**2. Detector.** The Community Fish Detector missed small and distant fish. The team labelled
every fish in ~1,000 frames sampled one per camera drop, starting from GDINO + CFD
pre-labels (`scripts/_2_detector/LABELLING.md`), and RF-DETR was fine-tuned from CFD:

```bash
cd scripts/_2_detector
python _21_select_frames.py && python _22_prelabel_frames.py && python _23_drop_crowded.py
python _24_upload_tasks.py                      # each labeller, into their CVAT
python _25_build_dataset.py --labels returned/  # the team's exports
python _26_train_detector.py                    # VM
python _27_eval_detector.py --weights runs/ft1a/checkpoint_best_total.pth --name ft1a --split valid
```

**3. Tracker.** SU-T (AAAI'26, vendored) tracks on motion alone; same-species fish look too
alike for appearance matching. Its settings were swept on 953 fish the team followed box by
box, tuning on half the stations and reporting the other half:

```bash
cd scripts/_3_tracker
python _31_collect_labels.py labels/annotations_raw    # -> labels/tracks.csv
python _32_detect_cache.py --weights ../../models/rfdetr_medium_ft1a.pth --cache cache_ft1a
python _34_sweep.py --cache cache_ft1a
```

**4. Classifier.** D6a: DINOv3 ViT-H+/16 reads four crops around each fish (the fish, 3×,
5× and the full frame); MCEAM lets the fish attend to its surroundings; one head over 321
species, trained with the HSLM loss so genus and family mistakes cost more. It came out of a
34-configuration study (`scripts/_4_classifier/research/`). At inference, logit adjustment
lifts rare species without retraining.

```bash
python scripts/_4_classifier/_41_train_classifier.py     # config.yaml training: (VM, L40S 48 GB)
python scripts/_4_classifier/_41_train_classifier.py --dataset scripts/_4_classifier/datasets/<name>.yaml
```

Any other dataset trains the same architecture and recipe: copy
`scripts/_4_classifier/datasets/example.yaml` and point it at a CSV of fish boxes on full images
(`file_name, x0, y0, x1, y1, species`, optional `genus, family`, and a group column such as site
or video so one scene never spans train and test). Without genus/family, set `hslm: false`.

**5. Verdict per fish.** Each fish is classified when it appears and then every few frames.
The probabilities are averaged over its track and summed up the taxonomy, and the verdict is
the most specific level the evidence supports: species ≥ 0.5, genus ≥ 0.6, otherwise family.
MaxN per species (most individuals in one frame) gives richness, Shannon and Simpson.

**Run it.**

```bash
python scripts/_9_inference/run_video.py --video clip.mp4 --out_dir out    # annotated.mp4, fish.json, summary.json, annotations.zip (tracks: CSV, JSON, CVAT XML)
python scripts/_9_inference/worker.py      # VM: serves the website's upload queue (SUPABASE_URL, SUPABASE_SERVICE_KEY)
python scripts/_5_end_to_end/_51_anchor_test.py --clips <stage3_clips> --name ft1a   # whole-pipeline score
```

In code:

```python
from bioreef.config import InferenceConfig
from bioreef._9_inference_pipeline.models import load_models
from bioreef._9_inference_pipeline._93_run import run_video

cfg = InferenceConfig.from_yaml("config.yaml")
result = run_video("clip.mp4", load_models(cfg), cfg)
result.verdicts, result.summary["maxn"]
```

## Tried and dropped

These were built, measured and left out; the code is in git history at tag `pre-cleanup`.

| idea | why it went |
|---|---|
| WaterNet colour restoration before detection | cost 5.6 points of detector recall |
| YOLOv11 detector | replaced by RF-DETR (CFD), then the ft1a fine-tune |
| BoT-SORT / appearance Re-ID tracker | SU-T motion-only tracked better on schools of look-alike fish |
| offline track stitching, tiled detection | no measurable gain |
| Stage 3 temporal classifier (BiGRU over tracks) | motion added nothing over averaging the frames (0.977 vs 0.976 shuffled) |
| frozen ViT-B classifier with the old trainer | 13 known bugs; replaced by D6a and its fixed trainer |
