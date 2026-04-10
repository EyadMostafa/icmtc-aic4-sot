import torch
from typing import Tuple, Dict

# -----------------------------------------------------------------------------
# MASTER TENSOR CONTRACT
# -----------------------------------------------------------------------------
# These shapes represent the fixed interface boundaries between tiers in the
# AeroOrchestra-SOT system. Modules should enforce these shapes where applicable.

# 1. Tier 1 (DAE) Outputs -> Tier 2 (Student) Inputs
SHAPE_IN_S2D_SEARCH = (None, 12, 128, 128)      # (B, 12, 128, 128)
SHAPE_IN_S2D_TEMPLATE = (None, 12, 64, 64)      # (B, 12, 64, 64)

# 2. Tier 2 Internal Backbone Features
SHAPE_TEMPLATE_KERNEL = (None, 128, 7, 7)       # (B, 128, 7, 7)
SHAPE_SEARCH_FEATURES = (None, 128, 21, 21)     # (B, 128, 21, 21)

# 3. Tier 2 Correlated Features (after DW-XCorr)
SHAPE_CORR_MAP = (None, 1, 15, 15)              # (B, 1, 15, 15)

# 4. Tier 2 Head Outputs
SHAPE_CLS_MAP = (None, 1, 15, 15)               # (B, 1, 15, 15) focal classification
SHAPE_REG_MAP = (None, 4, 15, 15)               # (B, 4, 15, 15) regression (LRTB)
SHAPE_CTR_MAP = (None, 1, 15, 15)               # (B, 1, 15, 15) centerness
SHAPE_OUT_IOU = (None, 1)                       # (B, 1) scalar IoU score
SHAPE_REID_EMBED = (None, 128)                  # (B, 128) L2-normalised Re-ID embedding

# 5. Tier 3 (CfC) Interactions
SHAPE_H_STATE = (None, 128)                     # (B, 128) hidden state
SHAPE_GAMMA = (None, 128)                       # (B, 128) temporal scaling
SHAPE_BETA = (None, 128)                        # (B, 128) temporal shifting

# 6. Final Tracking Output format
SHAPE_OUT_LRTB = (None, 4)                      # (B, 4) box coordinates
SHAPE_OUT_CLS = (None, 1)                       # (B, 1) scalar confidence


def verify_shape(tensor: torch.Tensor, expected_shape: tuple, name: str = "Tensor"):
    """
    Utility to assert tensor shapes at module boundaries.
    `expected_shape` uses `None` to denote any size (typically Batch dimension).
    """
    if len(tensor.shape) != len(expected_shape):
        raise ValueError(f"{name}: Expected {len(expected_shape)} dims {expected_shape}, got {tensor.shape}")
    
    for act, exp in zip(tensor.shape, expected_shape):
        if exp is not None and act != exp:
            raise ValueError(f"{name}: Expected shape {expected_shape}, got {tensor.shape}")
