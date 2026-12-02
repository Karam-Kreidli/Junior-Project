"""Step 3.3: score SU-T on the labelled fish (labels/tracks.csv), at the settings in config.yaml.

The labels box only the fish the labellers followed, so this scores those fish, not the scene:
tracks on unlabelled fish are ignored, and two unlabelled fish merging is invisible. Per labelled
fish, each frame its box is matched one-to-one (IoU >= 0.5, Hungarian) to a tracked box:
  coverage   share of the fish's frames matched to some track
  ids        distinct track IDs matched over its life (1 = never split)
  switches   times the matched ID changes between consecutive matched frames
  main_share share of its frames covered by its single most common ID (ID recall)
  transfers  a track that was on this fish later sits > 1 box-diagonal away from it while
             the fish is still labelled (the ID moved to another object)
  det_recall share of the fish's frames with ANY detection (conf >= 0.1) at IoU >= 0.5:
             the detector's ceiling for coverage

    python _33_eval_labelled.py --cache cache_ft1a      # after _32_detect_cache.py --cache cache_ft1a
Writes labelled_results.csv (one row per fish).
"""

import argparse
import csv
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from _32_detect_cache import HERE, LABELS, REPO, cache_path

IOU = 0.5
DET_FLOOR = 0.1


def iou(a, b):
    """(N,4) x (M,4) xyxy -> (N,M)."""
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    area = lambda x: np.prod(x[:, 2:] - x[:, :2], axis=1)
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def load_labels(path=LABELS):
    """tracks.csv -> {rel_clip_path: {track: {frame: xyxy}}}."""
    out = defaultdict(lambda: defaultdict(dict))
    for r in csv.DictReader(open(path, newline="")):
        if r["outside"] == "0":
            out[r["path"]][r["track"]][int(r["frame"])] = np.array(
                [float(r[k]) for k in ("x0", "y0", "x1", "y1")])
    return {k: dict(v) for k, v in out.items()}


def track_clip(dets, floor, track_thresh, iou_threshold, max_age, min_hits=3):
    """SU-T over cached detections -> per frame [(track_id, x1, y1, x2, y2), ...], every confirmed
    track's full history (including its frames before confirmation), as the pipeline keeps it."""
    from bioreef._3_track import SUTTracker
    t = SUTTracker(track_thresh=track_thresh, iou_threshold=iou_threshold, max_age=max_age, min_hits=min_hits)
    for d in dets:
        d = d[d[:, 4] >= floor].astype(np.float64)
        xywh = d[:, :4].copy()
        xywh[:, 2:] -= xywh[:, :2]
        t.update(xywh, d[:, 4])
    out = [[] for _ in range(len(dets))]
    for tr in t.get_all_tracks():
        for f, b, _ in tr.frame_history:
            out[f].append((tr.track_id, b[0], b[1], b[0] + b[2], b[1] + b[3]))
    return out


def score(gt, pred, dets):
    """gt {gid: {f: xyxy}}, pred [frame][(tid, x1,y1,x2,y2)], dets [frame](K,5) -> list of per-fish dicts."""
    matched = defaultdict(dict)                       # gid -> {frame: tid}
    for f in sorted({f for t in gt.values() for f in t}):
        if f >= len(pred) or not pred[f]:
            continue
        gids = [g for g in gt if f in gt[g]]
        P = pred[f]
        ious = iou(np.array([gt[g][f] for g in gids]), np.array([p[1:] for p in P]))
        r, c = linear_sum_assignment(-ious)
        for i, j in zip(r, c):
            if ious[i, j] >= IOU:
                matched[gids[i]][f] = P[j][0]
    pred_box = defaultdict(dict)                      # tid -> {frame: xyxy}
    for f, P in enumerate(pred):
        for tid, *b in P:
            pred_box[tid][f] = np.array(b)
    rows = []
    for g, boxes in gt.items():
        m = matched[g]
        seq = [m[f] for f in sorted(m)]
        ids = set(seq)
        transfers = 0
        for tid in ids:                               # did a track that was on g wander off while g is still here?
            first = min(f for f in m if m[f] == tid)
            for f, pb in sorted(pred_box[tid].items()):
                if f > first and f in boxes and m.get(f) != tid:
                    gb = boxes[f]
                    diag = np.hypot(gb[2] - gb[0], gb[3] - gb[1])
                    if np.linalg.norm((pb[:2] + pb[2:]) / 2 - (gb[:2] + gb[2:]) / 2) > diag:
                        transfers += 1
                        break
        n = len(boxes)
        det_hit = sum(1 for f, gb in boxes.items() if f < len(dets) and len(d := dets[f][dets[f][:, 4] >= DET_FLOOR])
                      and iou(gb[None], d[:, :4]).max() >= IOU)
        rows.append(dict(frames=n, coverage=len(m) / n, ids=len(ids),
                         switches=sum(a != b for a, b in zip(seq, seq[1:])),
                         main_share=(max(seq.count(t) for t in ids) / n) if ids else 0.0,
                         transfers=transfers, det_recall=det_hit / n))
    return rows


def main():
    from bioreef.config import InferenceConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=str(LABELS))
    ap.add_argument("--cache", default="cache", help="detection cache folder (one per detector)")
    ap.add_argument("--config", default=str(REPO / "config.yaml"))
    a = ap.parse_args()
    cfg = InferenceConfig.from_yaml(a.config)

    labels = load_labels(a.labels)
    clips = [(c, g) for c, g in labels.items() if g and cache_path(c, a.cache).exists()]
    print(f"{len(clips)} of {len(labels)} labelled clips have cached detections in {a.cache}/ "
          f"(run _32_detect_cache.py first), {sum(len(g) for _, g in clips)} fish")
    rows = []
    for i, (rel, gt) in enumerate(clips, 1):
        dets = list(np.load(cache_path(rel, a.cache), allow_pickle=True)["dets"])
        pred = track_clip(dets, cfg.conf_threshold, cfg.track_thresh, cfg.iou_threshold, cfg.max_age, cfg.min_hits)
        rows += [dict(clip=rel, **r) for r in score(gt, pred, dets)]
        if i % 50 == 0:
            print(f"[{i}/{len(clips)}]", flush=True)

    m = lambda key: np.mean([r[key] for r in rows])
    print(f"fish {len(rows)}  det_recall {m('det_recall'):.3f}  coverage {m('coverage'):.3f}  "
          f"1-ID fish {np.mean([r['ids'] == 1 for r in rows]):.2%}  ids/fish {m('ids'):.2f}  "
          f"switch/fish {m('switches'):.2f}  main_share {m('main_share'):.3f}  "
          f"transfers {sum(r['transfers'] for r in rows)}")
    with open(HERE / "labelled_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
