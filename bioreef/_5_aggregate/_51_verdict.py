"""
Step 5a: one taxonomic verdict per fish (track).

Softmax each classified frame's logits, average the probabilities over the track (a
consensus over distributions, not a vote over argmaxes), sum them up the taxonomy, and
report the most specific level the evidence clears:

    species  if the top species  >= species_thresh
    genus    if the top genus    >= genus_thresh
    family   if the top family   >= family_thresh   (0 in deployment: always reached)
    unidentified otherwise, or when the track was never classified
"""

from typing import Dict, List, Optional

import numpy as np


def fish_verdict(track_id: int, logits: List[np.ndarray], maps, idx_to_sp: Dict[int, str],
                 species_thresh: float, genus_thresh: float, family_thresh: float) -> dict:
    """logits: the track's per-frame logit rows (frames it was classified on).
    maps: (species_to_genus, species_to_family, genus_names, family_names), from
    _1_preprocess._12_taxonomy.taxonomy_maps."""
    s2g, s2f, genus_names, family_names = maps
    out = {"track_id": track_id, "level": "unidentified", "name": "unidentified",
           "confidence": 0.0, "n_frames": len(logits)}
    if not logits:
        return out
    x = np.asarray(logits, dtype=np.float64)
    e = np.exp(x - x.max(axis=1, keepdims=True))
    species = (e / e.sum(axis=1, keepdims=True)).mean(axis=0)
    genus = np.zeros(len(genus_names))
    family = np.zeros(len(family_names))
    np.add.at(genus, np.asarray(s2g), species)
    np.add.at(family, np.asarray(s2f), species)

    for level, p, thresh, names in (("species", species, species_thresh, idx_to_sp),
                                    ("genus", genus, genus_thresh, genus_names),
                                    ("family", family, family_thresh, family_names)):
        i = int(p.argmax())
        if p[i] >= thresh:
            return {**out, "level": level, "name": names[i], "confidence": round(float(p[i]), 4)}
    return {**out, "confidence": round(float(species.max()), 4)}


def track_logits(frame_history) -> List[np.ndarray]:
    """The logit rows of a Track's history, skipping frames that were not classified."""
    return [lg for _, _, lg in frame_history if lg is not None]


def verdicts_for(tracks, maps, idx_to_sp, cfg) -> List[dict]:
    return [fish_verdict(t.track_id, track_logits(t.frame_history), maps, idx_to_sp,
                         cfg.species_thresh, cfg.genus_thresh, cfg.family_thresh) for t in tracks]


if __name__ == "__main__":
    # 2 species of genus 0 (family 0) and 1 species of genus 1 (family 0)
    maps = ([0, 0, 1], [0, 0, 0], ["G0", "G1"], ["F0"])
    names = {0: "G0 a", 1: "G0 b", 2: "G1 c"}
    v = lambda lg: fish_verdict(7, lg, maps, names, 0.5, 0.6, 0.0)
    assert v([np.array([5.0, 0, 0])])["name"] == "G0 a"                       # confident species
    r = v([np.array([2.0, 2.0, -5])])                                         # split within G0
    assert (r["level"], r["name"]) == ("genus", "G0"), r
    r = v([np.array([1.0, 0, 1.0])])                                          # split across genera
    assert (r["level"], r["name"]) == ("family", "F0"), r
    assert v([])["level"] == "unidentified"
    print("verdict self-check OK")
