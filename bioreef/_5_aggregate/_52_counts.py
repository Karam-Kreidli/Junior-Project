"""
Step 5b: survey counts from the per-fish verdicts.

MaxN per species: the most individuals of that species visible in a single frame. The BRUVS
standard, because it never double-counts a fish that leaves the view and comes back. Species
richness and the Shannon and Simpson indices are computed on the MaxN counts. Species-level
verdicts only.
"""

import math
from collections import Counter, defaultdict


def biodiversity(tracks, verdicts) -> dict:
    """tracks: [{track_id, frames: [(frame, xywh), ...]}]; verdicts: one dict per track."""
    sp = {v["track_id"]: v["name"] for v in verdicts if v["level"] == "species"}
    per_frame = defaultdict(Counter)
    for t in tracks:
        if t["track_id"] in sp:
            for f, _ in t["frames"]:
                per_frame[f][sp[t["track_id"]]] += 1
    maxn, maxn_frame = Counter(), {}
    for f in sorted(per_frame):
        for s, n in per_frame[f].items():
            if n > maxn[s]:
                maxn[s], maxn_frame[s] = n, f
    total = sum(maxn.values())
    p = [n / total for n in maxn.values()] if total else []
    return {"maxn": dict(maxn.most_common()), "maxn_frame": maxn_frame, "richness": len(maxn),
            "shannon": round(-sum(x * math.log(x) for x in p), 4),
            "simpson": round(1 - sum(x * x for x in p), 4) if p else 0.0}   # no species: 0, not 1
