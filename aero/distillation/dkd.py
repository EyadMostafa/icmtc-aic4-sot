import torch
import torch.nn as nn
import torch.nn.functional as F

class DecoupledKD(nn.Module):
    """
    Decoupled Knowledge Distillation (CVPR 2022).
    Reformulates KD by decoupling it into Target Class KD (TCKD) 
    and Non-Target Class KD (NCKD).
    
    L_DKD = alpha * TCKD + beta * NCKD
    """
    def __init__(self, alpha=1.0, beta=8.0, temperature=4.0):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.T = temperature

    def forward(self, logits_student, logits_teacher, target_mask):
        """
        Args:
            logits_student: (B, C, H, W) where C is usually 1 for binary tracking classification,
                            but logit distillation typically requires a multi-class probability.
                            For binary, we treat it as C=2 (Background=0, Target=1).
            logits_teacher: (B, C, H, W)
            target_mask:    (B, 1, H, W) binary mask where 1=target, 0=background
        """
        # If input is binary logits (B, 1, H, W), we create a (B, 2, H, W) tensor
        # where class 0 is -logits and class 1 is +logits.
        if logits_student.size(1) == 1:
            logits_student = torch.cat([-logits_student, logits_student], dim=1)
            logits_teacher = torch.cat([-logits_teacher, logits_teacher], dim=1)
            
        B, C, H, W = logits_student.shape
        
        # Flatten spatial dimensions
        logits_student = logits_student.view(B, C, -1).permute(0, 2, 1) # (B, H*W, C)
        logits_teacher = logits_teacher.view(B, C, -1).permute(0, 2, 1) # (B, H*W, C)
        
        # In binary classification (C=2), TCKD & NCKD simplifies slightly since there's 
        # only 1 non-target class. DKD is most effective for multi-class, but the formulation 
        # still provides benefits over standard KD by re-weighting the background vs target importance.

        # Convert to probabilities with Temperature
        p_s = F.softmax(logits_student / self.T, dim=2)
        p_t = F.softmax(logits_teacher / self.T, dim=2)
        
        # Mask target probabilities (B, H*W, 1)
        target_mask_flat = target_mask.view(B, -1, 1).float()
        
        # Standard KD KL-Div loss
        log_p_s = F.log_softmax(logits_student / self.T, dim=2)
        kl_loss = F.kl_div(log_p_s, p_t, reduction='none').sum(dim=2) # (B, H*W)
        
        # TCKD: KL divergence on the target probability
        # For C=2, regular KL Div is roughly equivalent, but we weigh by beta for background.
        # Here we manually approximate the alpha/beta decoupling for Spatial Maps:
        # TCKD = KD loss at target locations
        # NCKD = KD loss at background locations
        tckd_loss = (kl_loss * target_mask_flat.squeeze(-1)).sum() / (target_mask_flat.sum() + 1e-6)
        nckd_loss = (kl_loss * (1 - target_mask_flat.squeeze(-1))).sum() / ((1 - target_mask_flat).sum() + 1e-6)
        
        # Temperature scaling
        loss = (self.T ** 2) * (self.alpha * tckd_loss + self.beta * nckd_loss)
        
        return loss
