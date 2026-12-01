"""Step 3: track fish across frames (SU-T, motion only).

    _31_track        Track record: id, latest box, per-frame (frame, box, logits) history
    _32_sut_tracker  SU-T wrapped to take [x,y,w,h] boxes and return Tracks
    sut/             vendored SU-T (MIT)
"""

from ._31_track import Track
from ._32_sut_tracker import SUTTracker

__all__ = ["Track", "SUTTracker"]
