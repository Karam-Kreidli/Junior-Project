"""
Step 1: turn raw data into model input. Shared by training and inference, so the
classifier sees the same crops in both.

    _11_frames        decode a video into (frame_id, BGR frame)
    _12_taxonomy      binomial class key, placeholder filter, species -> genus -> family tree
    _13_split         deployment-grouped train/val/test split (the 321-species benchmark)
    _14_context       4-stream context crops around a fish box (roi, 3x, 5x, full frame)
    _15_augmentation  training-only marine augmentation of the crops
    _16_dataset       training dataset: read frame -> crop -> augment -> normalize
"""
