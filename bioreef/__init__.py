"""
BioReef.ai: fish detection, tracking and species identification for BRUVS video.

Packages are numbered in the order data flows through them:

    _1_preprocess   video frames, taxonomy, dataset split, context crops (training + inference)
    _2_detect       RF-DETR fish detector (fine-tuned ft1a)
    _3_track        SU-T motion tracker
    _4_classify     DINOv3 ViT-H+ + MCEAM species classifier (D6a); _46 = its TRAINING pipeline
    _5_aggregate    one species/genus/family verdict per fish, then MaxN and diversity
    _9_inference_pipeline   the INFERENCE pipeline over one video: run 2 -> 3 -> 4 -> 5

Training pipeline:  bioreef/_4_classify/_46_training_pipeline.py   (run: scripts/_4_classifier/_41_train_classifier.py)
Inference pipeline: bioreef/_9_inference_pipeline/                (run: scripts/_9_inference/run_video.py, worker.py)
"""
