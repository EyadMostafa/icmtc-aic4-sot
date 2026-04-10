import torch
import torch.nn as nn
import torch.nn.functional as F
from aero.config import StudentConfig

class TargetAwareDistillation(nn.Module):
    """
    Target-Aware Adaptive Distillation.
    Instead of penalizing the student uniformly across the spatial map, 
    this heavily weights the distillation loss in the target region 
    and incorporates the teacher's target probability to soft-weight 
    clean/unreliable signals.
    """
    def __init__(self, target_weight=StudentConfig.TAD_TARGET_WEIGHT):
        super().__init__()
        self.target_weight = target_weight
        self.mse = nn.MSELoss(reduction='none')

    def forward(self, feat_student, feat_teacher, target_mask, teacher_prob_map=None):
        """
        Args:
            feat_student: (B, C, H, W) student feature map (e.g., backbone or corr_feat)
            feat_teacher: (B, C, H, W) teacher feature map (aligned)
            target_mask: (B, 1, H, W) binary mask of target location
            teacher_prob_map: (B, 1, H, W) optional confidence map from teacher
        """
        # Base feature discrepancy
        mse_pixelwise = self.mse(feat_student, feat_teacher).mean(dim=1, keepdim=True)  # (B, 1, H, W)
        
        # Base weight: 1.0 for background, TARGET_WEIGHT for foreground
        weight_map = torch.ones_like(target_mask)
        weight_map[target_mask > 0.5] = self.target_weight
        
        # Adaptive adjustment: 
        # If teacher confidence is provided, down-weight if teacher is highly uncertain
        if teacher_prob_map is not None:
            # teacher_prob_map is typically [0, 1]. For foreground we want high prob. 
            # For background, high negative prob (low value).
            # We scale the weight map by the teacher's clarity.
            clarity = torch.where(target_mask > 0.5, teacher_prob_map, 1.0 - teacher_prob_map)
            weight_map = weight_map * clarity

        # Apply weights
        loss = (mse_pixelwise * weight_map).sum() / (weight_map.sum().clamp(min=1e-6))
        
        return loss
