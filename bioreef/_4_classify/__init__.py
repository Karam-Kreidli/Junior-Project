"""
Step 4: name the species of each detected fish (D6a, 321 OzFish species).

    _41_backbone     DINOv3 ViT-H+/16 per context stream -> [CLS] + patch tokens
    _42_mceam        the fish [CLS] cross-attends to the 3x / 5x / full-frame context
    _43_classifier   backbone -> MCEAM -> linear head (parameter names = the checkpoint's)
    _44_hslm_loss    training loss: species CE + genus/family terms
    _45_metrics      macro accuracy, hierarchical distance, head/medium/tail, top-k
    _46_training_pipeline  the classifier TRAINING pipeline (D6a recipe, any dataset)

_41 to _43 are byte-for-byte the research repo's model code apart from imports and
docstrings: the trained weights load only into these exact module and parameter names.
"""
