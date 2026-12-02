"""
The INFERENCE pipeline: the deployed chain over one video (steps 1 -> 5).
Training lives in bioreef/_4_classify/_46_training_pipeline.py.

    models                 load detector, classifier (+ logit prior), taxonomy once
    _91_detect_classify    pass 1: detect every frame, track, classify each fish every N frames
    _92_track_verdicts     pass 2: track the stored boxes, one verdict per fish
    _93_run                run_video(): both passes + MaxN / diversity summary
"""
