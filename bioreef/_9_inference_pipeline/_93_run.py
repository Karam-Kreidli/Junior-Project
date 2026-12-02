"""
The deployed pipeline on one video:

    frames (1) -> detect (2) + track (3) + classify (4)   pass 1, _91
               -> track (3) + verdict per fish (5)        pass 2, _92
               -> MaxN, richness, Shannon, Simpson (5)

    models = load_models(InferenceConfig.from_yaml())
    result = run_video("clip.mp4", models, cfg)
    result.tracks, result.verdicts, result.summary

Rendering the annotated video and the dashboard upload live in scripts/_9_inference.
"""

from dataclasses import dataclass
from typing import Callable, List, Optional

from bioreef._1_preprocess._11_frames import VideoFrames
from bioreef._5_aggregate._52_counts import biodiversity
from bioreef._9_inference_pipeline._91_detect_classify import Detections, detect_and_classify
from bioreef._9_inference_pipeline._92_track_verdicts import track_and_name


@dataclass
class Result:
    detections: Detections
    tracks: List[dict]          # per fish: {track_id, frames: [(frame, [x,y,w,h]), ...]}
    verdicts: List[dict]        # per fish, same order: {track_id, level, name, confidence, n_frames}
    summary: dict               # frames, fish_tracked, verdict_levels, maxn, richness, shannon, simpson
    fps: float


def run_video(video: str, models, cfg, progress: Optional[Callable[[float], None]] = None) -> Result:
    """progress(fraction in [0, 1]) is called every 100 frames of pass 1."""
    src = VideoFrames(video)

    def frames():
        for i, item in enumerate(src):
            if progress and i % 100 == 0:
                progress(i / max(len(src), 1))
            yield item

    det = detect_and_classify(frames(), models, cfg)
    tracks, verdicts = track_and_name(det, models, cfg)
    levels = {}
    for v in verdicts:
        levels[v["level"]] = levels.get(v["level"], 0) + 1
    summary = {"frames": len(src), "fish_tracked": len(tracks), "verdict_levels": levels,
               **biodiversity(tracks, verdicts)}
    return Result(det, tracks, verdicts, summary, src.fps)
