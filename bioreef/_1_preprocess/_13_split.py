"""
Leakage-safe, deployment-grouped train/val/test split: the 321-species OzFish benchmark
the classifier (D6a) was trained and scored on.

WHY GROUPED:
    The OzFish crops are frames from BRUVS stereo deployments. file_name encodes
    the deployment and camera:  A000001_L.avi.5107.png
                                ^^^^^^^ deployment   ^^^^ frame
    The same fish individual appears across consecutive frames AND in both the
    _L and _R stereo cameras of one deployment. A crop-level random shuffle
    therefore scatters near-duplicate views of the same individual across
    train/val/test, leaking identity and inflating test accuracy. The grouping
    unit must be the DEPLOYMENT (A000001), so every crop from one deployment
    lands entirely on one side.

WHAT THIS PRODUCES:
    A reproducible (seeded) ~70/15/15 split over deployments, stratified so each
    species is represented across folds as far as grouping allows. Species that
    live in too few deployments to split are placed deterministically (see
    _greedy_grouped_split) and reported — they are a documented limitation, not
    a silent leak.

Inclusion: non-placeholder species with >= 20 crops in >= 3 deployments.
"""

import logging
import math
import os
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

from bioreef._1_preprocess._12_taxonomy import binomial, get_taxonomy_tree, is_placeholder_species

logger = logging.getLogger(__name__)


def deployment_id(file_name: str) -> str:
    """Group key: the deployment prefix before the camera side.
    'A000001_L.avi.5107.png' -> 'A000001'. Both stereo cameras share it."""
    return file_name.split("_")[0]


# Crop files carry an annotation-tool suffix after the raw-frame name, e.g.
#   frame name in CSV:  A000001_L.avi.5107.png
#   file on disk:       A000001_L.avi.5107.png-16944-1.png
# The trailing "-<id>-<n>.png" is an exporter/CVAT id (NOT the CSV uid — verified:
# the numbers reference a different deployment), so it must be stripped, not used
# as a key. This recovers the frame name that matches the CSV file_name column.


def _frame_prefix(filename: str) -> str:
    """Strip the crop suffix to recover the raw-frame name used in the CSV.
    'A000001_L.avi.5107.png-16944-1.png' -> 'A000001_L.avi.5107.png'.
    A name without the suffix is returned unchanged."""
    import re
    return re.sub(r"\.png-\d+-\d+\.png$", ".png", filename)


def _build_frame_index(search_dirs):
    """Map each raw-frame name -> its actual file path on disk, across all search
    dirs. Scans each directory once (first dir wins on collision), so per-row
    lookup is O(1). Handles the suffixed crop naming AND plain exact names: a file
    is indexed under both its stripped frame name and its literal name."""
    index, collisions = {}, {}
    for d in search_dirs:
        if not d or not os.path.isdir(d):
            continue
        # sorted(): os.listdir order is filesystem-dependent, so on a collision
        # the "first wins" rule would resolve the same metadata row to different
        # files on different machines — results drifting with neither the split
        # seed nor the model seed changing. Sorting makes the choice deterministic.
        for fn in sorted(os.listdir(d)):
            path = os.path.join(d, fn)
            for key in (_frame_prefix(fn), fn):     # frame name and literal name
                if key in index and index[key] != path:
                    collisions.setdefault(key, [index[key]]).append(path)
                index.setdefault(key, path)
    if collisions:
        n = len(collisions)
        ex = "; ".join(f"{k} -> {v[0]} | {v[1]}" for k, v in list(collisions.items())[:3])
        logger.warning(
            "%d frame name(s) resolve to more than one file on disk; the "
            "lexicographically first is used. Verify these are the same image — "
            "a genuine collision silently trains on the wrong crop. Examples: %s",
            n, ex,
        )
    return index


def _load_rows(csv_path: str, img_dir: str, extra_img_dirs, filter_placeholders,
               strict_images: bool = False, group_column=None):
    """Read the metadata CSV into raw samples with resolved image paths.
    Each row -> {img_path, bbox(xywh), species, deployment}.

    Rows whose image is missing are skipped BEFORE the species filters and the
    split are computed — so an incomplete frame directory silently yields a
    DIFFERENT benchmark (different species count, class indices, deployment
    assignment and split sizes) with only a warning. strict_images=True refuses
    that: any missing image is a hard error, which is what a pinned benchmark
    wants. Set training.strict_images in config.yaml (default False keeps
    the permissive behaviour for exploratory/partial-data use)."""
    import pandas as pd

    df = pd.read_csv(csv_path)
    search_dirs = [img_dir] + list(extra_img_dirs or [])
    # Index the frame directories once (crop files are named <frame>.png-<id>-<n>.png;
    # the CSV stores <frame>.png), so each CSV row resolves to a real file in O(1).
    frame_index = _build_frame_index(search_dirs)
    raw = []
    n_missing_img = 0
    missing_examples = []
    bad_bbox = 0
    bad_examples = []
    for _, row in df.iterrows():
        epithet = row.get("species")
        if not isinstance(epithet, str) or epithet.strip() == "":
            continue
        if filter_placeholders and is_placeholder_species(epithet):
            continue

        # Class label is the full binomial (genus + epithet), not the bare
        # epithet — two genera can share an epithet and must stay distinct classes.
        sp = binomial(row.get("genus"), epithet)

        fname = row["file_name"]
        # Match by the indexed frame name; fall back to a literal path check.
        img_path = frame_index.get(fname)
        if img_path is None:
            cand = os.path.join(img_dir, fname)
            if os.path.exists(cand):
                img_path = cand
        if img_path is None:
            n_missing_img += 1
            if strict_images:
                missing_examples.append(fname)
            continue

        # Validate the box before it becomes a crop. A degenerate box (x1<=x0)
        # yields a zero/negative-size crop that crashes deep in a DataLoader
        # worker (or, after 5x context expansion, a huge allocation). NaN/inf
        # coords also slip past int() as garbage. Collect and report rather than
        # dying on the first, so a data-quality pass sees them all at once.
        try:
            bx0, by0, bx1, by1 = (float(row["x0"]), float(row["y0"]),
                                  float(row["x1"]), float(row["y1"]))
        except (ValueError, TypeError):
            bad_bbox += 1
            if len(bad_examples) < 5: bad_examples.append(f"{fname}: non-numeric bbox")
            continue
        if not all(map(math.isfinite, (bx0, by0, bx1, by1))) or bx1 <= bx0 or by1 <= by0:
            bad_bbox += 1
            if len(bad_examples) < 5:
                bad_examples.append(f"{fname}: bbox ({bx0},{by0},{bx1},{by1})")
            continue
        # Reject only ABSURD boxes — a dimension beyond any real BRUVS frame. A
        # positive-but-huge box (e.g. 100000 px wide) passes the x1>x0 check yet
        # would allocate a giant 3x/5x context array and produce garbage. NOTE:
        # slightly-negative origins (e.g. x0=-18) are LEGITIMATE — a detection box
        # clipped at the frame edge — and _extract_crop clamps them correctly, so
        # do NOT reject them. MAX_DIM is a generous ceiling (well above 4K).
        MAX_DIM = 12000
        if (bx1 - bx0) > MAX_DIM or (by1 - by0) > MAX_DIM:
            bad_bbox += 1
            if len(bad_examples) < 5:
                bad_examples.append(f"{fname}: oversized bbox ({bx0},{by0},{bx1},{by1})")
            continue
        # floor the mins, ceil the maxes — NOT int() on all four. int() truncates,
        # so a sub-pixel box like (1.2, 1.8) would collapse to int 1..1 = zero
        # width AFTER passing the float check. floor/ceil keeps it >= 1px.
        x0, y0 = math.floor(bx0), math.floor(by0)
        x1, y1 = math.ceil(bx1), math.ceil(by1)
        raw.append({
            "img_path": img_path,
            "bbox": [x0, y0, x1 - x0, y1 - y0],  # xyxy -> xywh for ContextHarvester
            "species": sp,                        # full binomial = the class label
            # the leakage group: a CSV column (any dataset) or OzFish's deployment prefix
            "deployment": str(row[group_column]) if group_column else deployment_id(fname),
            # Stable per-crop identity for the released split. Frame name alone
            # is NOT unique: one frame can hold several fish of the same species
            # (22,223 rows in seed-0 share a file_name), so file_name+species
            # cannot tell those annotations apart. The bbox is what distinguishes
            # them, and it is derived from the row content, so it survives a
            # reordering of the CSV where a positional index would not.
            "annotation_id": f"{fname}|{x0},{y0},{x1},{y1}",
        })

    if n_missing_img:
        if strict_images:
            sample = ", ".join(missing_examples[:5])
            raise SystemExit(
                f"[strict_images] {n_missing_img} CSV rows have no image on disk "
                f"(searched {search_dirs}). Skipping them would silently change the "
                f"benchmark — species count, class indices, deployment assignment and "
                f"split sizes all shift. Fix the frame directory, or set "
                f"training.strict_images: false to allow partial data.\n"
                f"  first missing: {sample}"
            )
        logger.warning("%d rows skipped (image not found on disk). The benchmark is "
                       "defined by the RESOLVED rows — set training.strict_images: true "
                       "to make this an error instead.", n_missing_img)
    if bad_bbox:
        msg = (f"{bad_bbox} rows have an invalid bounding box (non-numeric, "
               f"non-finite, or x1<=x0 / y1<=y0). Examples: {'; '.join(bad_examples)}")
        # For the FROZEN benchmark (strict_images), a malformed box silently changes
        # the crop set / species counts / split sizes — so it is a hard error, same
        # rationale as a missing image. For exploratory work it stays a warning.
        if strict_images:
            raise SystemExit(
                f"[strict_images] {msg}\nSkipping these would silently change the "
                f"benchmark. Fix or explicitly exclude the malformed annotations "
                f"(via a curation manifest), or set training.strict_images: false for "
                f"exploratory work.")
        logger.warning("%s (rows skipped; set training.strict_images: true to make this "
                       "an error for the final benchmark)", msg)

    # Duplicate-annotation guard. annotation_id = file_name + bbox; an EXACT duplicate
    # row would be counted twice -> inflated class frequencies (the logit prior) and
    # double training exposure of that crop.
    seen_ids = {}
    dup = 0
    dup_examples = []
    for r in raw:
        aid = r["annotation_id"]
        if aid in seen_ids:
            dup += 1
            if len(dup_examples) < 5:
                dup_examples.append(aid)
        else:
            seen_ids[aid] = True
    if dup:
        dmsg = (f"{dup} duplicate annotations (identical file_name + bbox). Examples: "
                f"{'; '.join(dup_examples)}")
        if strict_images:
            raise SystemExit(
                f"[strict_images] {dmsg}\nEach would be counted twice, inflating "
                f"class frequencies. De-duplicate the metadata "
                f"CSV before freezing the benchmark.")
        logger.warning("%s (kept as-is; set training.strict_images: true to reject)", dmsg)
    return raw


def _greedy_grouped_split(
    samples, ratios=(0.70, 0.15, 0.15), seed=0
) -> Dict[str, str]:
    """Assign each DEPLOYMENT to one fold (train/val/test), keeping deployments
    intact while spreading every species across folds as evenly as grouping
    allows.

    Algorithm (deterministic given seed): process species rarest-first; for each,
    walk its deployments (shuffled by seed) and send each unassigned deployment
    to whichever fold is currently most short of that species relative to its
    target share. This guarantees rare species seed val/test before common
    species saturate the folds. Returns {deployment_id: fold}.
    """
    import random

    rng = random.Random(seed)
    fold_names = ["train", "val", "test"]

    # deployment -> species multiset, and species -> deployments.
    dep_species = defaultdict(Counter)
    sp_deps = defaultdict(set)
    for s in samples:
        dep_species[s["deployment"]][s["species"]] += 1
        sp_deps[s["species"]].add(s["deployment"])

    total_crops = len(samples)
    target_crops = {f: r * total_crops for f, r in zip(fold_names, ratios)}

    dep_fold: Dict[str, str] = {}
    fold_crops = {f: 0 for f in fold_names}
    fold_sp_crops = {f: Counter() for f in fold_names}        # crops per species per fold
    sp_total = Counter(s["species"] for s in samples)

    # Rarest species first (fewest deployments, then fewest crops, then NAME).
    # The species name is the final tie-break so the order can't depend on dict/
    # set iteration order — that varies with PYTHONHASHSEED across processes and
    # would otherwise make the split non-reproducible run-to-run.
    species_order = sorted(sp_deps, key=lambda sp: (len(sp_deps[sp]), sp_total[sp], sp))

    for sp in species_order:
        # sorted() before shuffle: sp_deps[sp] is a set, whose iteration order is
        # hash-seed dependent; sort to a canonical order first so the seeded
        # shuffle is deterministic across processes.
        deps = sorted(d for d in sp_deps[sp] if d not in dep_fold)
        rng.shuffle(deps)
        for dep in deps:
            dep_crop_count = sum(dep_species[dep].values())
            # Score each fold by how much it still NEEDS this species, then by
            # overall capacity. Lower score = more deserving.
            def need(f):
                sp_target = ratios[fold_names.index(f)] * sp_total[sp]
                sp_deficit = sp_target - fold_sp_crops[f][sp]          # want positive
                cap_deficit = target_crops[f] - fold_crops[f]          # want positive
                # Prioritise species deficit; break ties on overall capacity.
                return (-sp_deficit, -cap_deficit)
            best = min(fold_names, key=need)
            dep_fold[dep] = best
            fold_crops[best] += dep_crop_count
            for s2, c in dep_species[dep].items():
                fold_sp_crops[best][s2] += c

    # Any deployment with no benchmark species touched above (shouldn't happen,
    # but be safe) goes to the most under-target fold. Sorted for determinism.
    for dep in sorted(dep_species):
        if dep not in dep_fold:
            best = min(fold_names, key=lambda f: fold_crops[f] - target_crops[f])
            dep_fold[dep] = best
            fold_crops[best] += sum(dep_species[dep].values())

    return dep_fold


def benchmark_species(raw, min_samples: int = 20, min_deployments: int = 3):
    """Apply the benchmark inclusion rules to raw samples and return the sorted
    list of kept species.

    A species is included iff it has >=min_samples crops AND appears in
    >=min_deployments distinct deployments. The deployment rule guarantees every
    kept species CAN be split across train/val/test (no unsplittable class), and
    is the leakage-motivated addition over a plain sample-count threshold.
    Placeholder species are already removed upstream in _load_rows.
    """
    sp_count = Counter(s["species"] for s in raw)
    sp_deps = defaultdict(set)
    for s in raw:
        sp_deps[s["species"]].add(s["deployment"])
    return sorted(
        sp for sp in sp_count
        if sp_count[sp] >= min_samples and len(sp_deps[sp]) >= min_deployments
    )


def split_dataset(
    csv_path: str,
    img_dir: str,
    min_samples: int = 20,
    min_deployments: int = 3,
    ratios: Tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 0,
    filter_placeholders: bool = True,
    extra_img_dirs: List[str] = None,
    strict_images: bool = False,
    group_column: str = None,
):
    """Build the leakage-safe deployment-grouped split. group_column: the CSV column whose
    value keeps rows together (site, video, ...); None = OzFish's deployment from file_name.

    Inclusion rules (the benchmark definition): non-placeholder species with
    >=min_samples crops AND >=min_deployments distinct deployments.

    Returns (train, val, test, num_classes, class_to_species, samples_per_class),
    matching the tuple the trainer expects. Each sample dict has img_path, bbox
    (xywh), class_idx, species, deployment.
    """
    raw = _load_rows(csv_path, img_dir, extra_img_dirs, filter_placeholders,
                     strict_images=strict_images, group_column=group_column)

    kept_species = benchmark_species(raw, min_samples, min_deployments)

    # Every class needs a genus and family: the HSLM loss, the metrics and the per-fish
    # genus/family fallback all look them up.
    tree = get_taxonomy_tree(csv_path)
    no_tax = [sp for sp in kept_species if sp not in tree]
    if no_tax:
        raise RuntimeError(
            f"{len(no_tax)} benchmark species have no taxonomy (genus/family) entry "
            f"in {csv_path} (e.g. {no_tax[:5]}). Fix the metadata CSV.")

    species_to_class = {sp: i for i, sp in enumerate(kept_species)}
    class_to_species = {i: sp for sp, i in species_to_class.items()}

    samples = [s for s in raw if s["species"] in species_to_class]
    for s in samples:
        s["class_idx"] = species_to_class[s["species"]]

    # Deployment-level grouped, species-stratified fold assignment.
    dep_fold = _greedy_grouped_split(samples, ratios=ratios, seed=seed)

    folds = {"train": [], "val": [], "test": []}
    for s in samples:
        folds[dep_fold[s["deployment"]]].append(s)

    # samples_per_class from TRAIN ONLY: it becomes the logit prior and the head/medium/tail
    # groups, neither of which may see val/test.
    sp_counts = [0] * len(kept_species)
    for s in folds["train"]:
        sp_counts[s["class_idx"]] += 1
    # A benchmark class with ZERO training examples can never be learned and has no
    # prior (log 0). Do NOT
    # silently clamp to 1 (which hides the condition) — a species that clears the
    # inclusion thresholds must actually land in TRAIN. Fail loudly instead.
    zero = [class_to_species[i] for i, c in enumerate(sp_counts) if c == 0]
    if zero:
        raise RuntimeError(
            f"{len(zero)} benchmark species have ZERO training crops after the "
            f"split (e.g. {zero[:5]}). The greedy grouped split failed to place "
            f"them into train, so they cannot be learned. "
            f"Fix the split (raise min_deployments, or enforce train coverage) "
            f"rather than training a class with no examples."
        )

    _log_split_summary(folds, dep_fold, kept_species, samples)

    return (folds["train"], folds["val"], folds["test"],
            len(kept_species), class_to_species, sp_counts)


def split_from_config(cfg):
    """split_dataset driven by the training config (config.yaml `training:`)."""
    return split_dataset(
        cfg.csv_path, cfg.img_dir,
        min_samples=cfg.min_samples,
        min_deployments=cfg.min_deployments,
        ratios=tuple(cfg.ratios),
        seed=cfg.split_seed,
        filter_placeholders=cfg.filter_placeholders,
        extra_img_dirs=cfg.extra_img_dirs,
        strict_images=cfg.strict_images,
        group_column=cfg.group_column,
    )


def _log_split_summary(folds, dep_fold, kept_species, samples):
    """Report split sizes, deployment disjointness, and species missing from
    val/test (the unsplittable-rare-species limitation)."""
    n = len(samples)
    deps_per_fold = defaultdict(set)
    for s in samples:
        deps_per_fold[dep_fold[s["deployment"]]].add(s["deployment"])

    logger.info("Leakage-safe split (deployment-grouped):")
    for f in ("train", "val", "test"):
        crops = len(folds[f])
        logger.info("  %-5s: %6d crops (%.1f%%) over %4d deployments",
                    f, crops, 100 * crops / max(1, n), len(deps_per_fold[f]))

    # Sanity: deployments must be disjoint across folds.
    all_sets = [deps_per_fold[f] for f in ("train", "val", "test")]
    overlap = (all_sets[0] & all_sets[1]) | (all_sets[0] & all_sets[2]) | (all_sets[1] & all_sets[2])
    if overlap:
        logger.error("LEAK: %d deployments appear in >1 fold: %s",
                     len(overlap), sorted(overlap)[:5])
    else:
        logger.info("  deployment disjointness: OK (no deployment in >1 fold)")

    # Species coverage per fold.
    fold_species = {f: set(s["species"] for s in folds[f]) for f in folds}
    missing_test = [sp for sp in kept_species if sp not in fold_species["test"]]
    missing_val = [sp for sp in kept_species if sp not in fold_species["val"]]
    if missing_test:
        logger.warning("  %d/%d species absent from TEST (too few deployments to "
                       "split): %s", len(missing_test), len(kept_species),
                       missing_test[:5])
    if missing_val:
        logger.warning("  %d/%d species absent from VAL: %s",
                       len(missing_val), len(kept_species), missing_val[:5])
