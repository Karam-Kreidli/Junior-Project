"""Step 3.4: sweep the SU-T settings and the detection floor against the labelled fish
(_33_eval_labelled.py metrics). Uses only cached detections (_32_detect_cache.py), no video.

Stations are split in two halves (fixed hash): pick the setting on the TUNE half, read its number
on the TEST half, so the reported score is not tuned on the fish it is reported on. The floor is
swept with the tracker because the pipeline drops boxes below conf_threshold before tracking, and
both live on the detector's confidence scale (a new detector means a new sweep).

    python _34_sweep.py --cache cache_ft1a      -> sweep_results_cache_ft1a.csv + table by tune main_share

Deployed (config.yaml): floor 0.3, track_thresh 0.5, iou 0.35 on ft1a boxes; test main_share
0.657 -> 0.732 against the CFD-era settings, almost all of it from the detector.
"""

import csv
import itertools
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from _33_eval_labelled import HERE, LABELS, cache_path, load_labels, score, track_clip

TRACK = dict(floor=[0.1, 0.2, 0.3, 0.4], track_thresh=[0.4, 0.5, 0.6], iou_threshold=[0.25, 0.35], max_age=[30])
CURRENT = (0.3, 0.5, 0.35)                   # deployed: conf_threshold, track_thresh, iou_threshold


def half(rel):
    """0 = tune, 1 = test; by station (deployment camera) so a site never sits in both."""
    import zlib
    station = rel.split("__")[1].split(".")[0]          # Genus_species/001__G000228_L.avi.47513.mp4
    return zlib.crc32(station.encode()) % 2


def load(labels, cache):
    clips = []
    for rel, gt in load_labels(labels).items():
        p = cache_path(rel, cache)
        if p.exists():
            clips.append((rel, gt, list(np.load(p, allow_pickle=True)["dets"])))
    return clips


def run_setting(args):
    (floor, thresh, iou, age), clips = args
    rows = []
    for rel, gt, dets in clips:
        rows += [dict(species=rel.split("/")[0], half=half(rel), multi=len(gt) > 1, **r)
                 for r in score(gt, track_clip(dets, floor, thresh, iou, age), dets)]
    return floor, thresh, iou, age, rows


def summary(rs):
    m = lambda k: float(np.mean([r[k] for r in rs]))
    return dict(fish=len(rs), coverage=m("coverage"), one_id=float(np.mean([r["ids"] == 1 for r in rs])),
                ids=m("ids"), switches=m("switches"), main_share=m("main_share"),
                transfers=sum(r["transfers"] for r in rs))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=str(LABELS))
    ap.add_argument("--cache", default="cache", help="detection cache folder (one per detector)")
    a = ap.parse_args()
    clips = load(a.labels, a.cache)
    print(f"{len(clips)} clips with cached detections")
    settings = list(itertools.product(TRACK["floor"], TRACK["track_thresh"], TRACK["iou_threshold"], TRACK["max_age"]))
    with ProcessPoolExecutor() as ex:
        results = list(ex.map(run_setting, [(s, clips) for s in settings]))

    table = []
    for floor, thresh, iou, age, rs in results:
        tune, test = [r for r in rs if r["half"] == 0], [r for r in rs if r["half"] == 1]
        row = dict(floor=floor, track_thresh=thresh, iou=iou, max_age=age,
                   **{f"tune_{k}": v for k, v in summary(tune).items()},
                   test_main=summary(test)["main_share"], test_cover=summary(test)["coverage"],
                   test_ids=summary(test)["ids"], test_transfers=summary(test)["transfers"],
                   test_multi_main=summary([r for r in test if r["multi"]])["main_share"],
                   all_main=summary(rs)["main_share"], det_recall=float(np.mean([r["det_recall"] for r in rs])))
        table.append(row)
    table.sort(key=lambda r: -r["tune_main_share"])
    current = next(r for r in table if (r["floor"], r["track_thresh"], r["iou"]) == CURRENT)
    print(f"tune fish {current['tune_fish']}, test fish {sum(1 for r in results[0][4] if r['half'] == 1)}, "
          f"det_recall {current['det_recall']:.3f}; today's settings {CURRENT}: "
          f"test main {current['test_main']:.3f}")
    out = "sweep_results.csv" if a.cache == "cache" else f"sweep_results_{a.cache}.csv"
    with open(HERE / out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    keys = ["floor", "track_thresh", "iou", "tune_main_share", "tune_ids", "tune_transfers",
            "test_main", "test_multi_main", "test_ids", "test_transfers", "test_cover"]
    print("  ".join(f"{k:>11}" for k in keys))
    for r in table:
        print("  ".join(f"{r[k]:>11.3f}" if isinstance(r[k], float) else f"{str(r[k]):>11}" for k in keys))


if __name__ == "__main__":
    main()
