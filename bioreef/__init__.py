"""
BioReef.ai: fish detection, tracking and species identification for BRUVS video.

Packages are numbered in the order data flows through them:

    _1_preprocess   video frames, taxonomy, dataset split, context crops (training + inference)
    _2_detect       RF-DETR fish detector (fine-tuned ft1a)
    _3_track        SU-T motion tracker
    _4_classify     DINOv3 ViT-H+ + MCEAM species classifier (D6a) and its training
    _5_aggregate    one species/genus/family verdict per fish, then MaxN and diversity
    _9_pipeline     the deployed chain over one video: load models, run 2 -> 3 -> 4 -> 5
"""
