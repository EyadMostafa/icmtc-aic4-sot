import torch
import torch.nn as nn
from typing import Dict, List, Optional
from aero.config import StudentConfig
from aero.distillation.feature_align import ChannelShuffleAlignment
from aero.distillation.dkd import DecoupledKD
from aero.distillation.tad import TargetAwareDistillation
from aero.distillation.amtw import AdaptiveMultiTeacherWeighting

class DistillationWrapper(nn.Module):
    """
    Integration point for the Teammates' Teacher Council outputs.
    Accepts arbitrary teacher feature maps, aligns them, and computes
    the combined DKD+TAD distillation loss dynamically weighted by AMTW.
    """
    def __init__(self, 
                 student_channels=128, 
                 teacher_channels_dict: Dict[str, int] = None,
                 config=StudentConfig):
        """
        Args:
            teacher_channels_dict: e.g., {'assistant_15m': 256, 'dinov2': 512}
        """
        super().__init__()
        self.config = config
        
        # We need a generic dictionary if not provided, assuming teammates 
        # might just plug in dynamic teachers. We create them on the fly if needed
        # but nn.Modules must be registered.
        self.aligners = nn.ModuleDict()
        if teacher_channels_dict:
            for name, ch in teacher_channels_dict.items():
                self.aligners[name] = ChannelShuffleAlignment(student_channels, ch)
                
        self.dkd = DecoupledKD(alpha=config.DKD_ALPHA, beta=config.DKD_BETA, temperature=config.DKD_TEMPERATURE)
        self.tad = TargetAwareDistillation(target_weight=config.TAD_TARGET_WEIGHT)
        
        # AMTW dynamically weights the teachers
        num_teachers = len(teacher_channels_dict) if teacher_channels_dict else 1
        self.amtw = AdaptiveMultiTeacherWeighting(num_teachers=num_teachers)

    def register_teacher(self, name: str, teacher_channels: int, student_channels: int = 128):
        """ Allow runtime registration of new teachers. """
        if name not in self.aligners:
            self.aligners[name] = ChannelShuffleAlignment(student_channels, teacher_channels)
            
            # Reconstruct AMTW with new count 
            # Note: In PyTorch, dynamically changing parameters mid-training resets optimizer blocks.
            # Best to define all teachers at initialization.
            self.amtw = AdaptiveMultiTeacherWeighting(num_teachers=len(self.aligners))

    def compute_distill_loss(
        self,
        student_hooks: Dict[str, torch.Tensor],
        teacher_features: Dict[str, torch.Tensor],
        teacher_logits: Dict[str, torch.Tensor],
        gt_mask: torch.Tensor,
        teacher_probs: Optional[Dict[str, torch.Tensor]] = None
    ) -> torch.Tensor:
        """
        Computes the complete distillation loss.
        
        Args:
            student_hooks: From StudentTracker.get_distillation_hooks()
                keys: 'search_backbone_feat', 'corr_feat', 'cls_logits'
            teacher_features: Dict mapping teacher_name -> feature tensor
            teacher_logits:   Dict mapping teacher_name -> classification logits
            gt_mask:          (B, 1, H, W) target segmentation mask
            teacher_probs:    Optional confidence maps for TAD
            
        Returns:
            Tensor: Combined distillation scalar loss
        """
        teacher_losses = []
        
        for name, t_feat in teacher_features.items():
            if name not in self.aligners:
                # lazy init if missing with default assumption that channels match
                self.register_teacher(name, t_feat.size(1), student_hooks['search_backbone_feat'].size(1))
            
            # 1. Feature Alignment
            s_feat = student_hooks['search_backbone_feat']
            s_feat_aligned = self.aligners[name](s_feat)
            
            # 2. TAD Loss on features
            t_prob = teacher_probs.get(name) if teacher_probs else None
            
            # Interpolate mask and prob to match feature resolution
            feat_size = s_feat_aligned.shape[-2:]
            gt_mask_feat = gt_mask
            if gt_mask_feat.shape[-2:] != feat_size:
                gt_mask_feat = torch.nn.functional.interpolate(gt_mask_feat, size=feat_size, mode='nearest')
            
            if t_prob is not None and t_prob.shape[-2:] != feat_size:
                t_prob = torch.nn.functional.interpolate(t_prob, size=feat_size, mode='nearest')
                
            loss_tad = self.tad(s_feat_aligned, t_feat, gt_mask_feat, t_prob)            
            # 3. DKD Loss on logits (Requires generic reshaping depending on head dims)
            s_logits = student_hooks['cls_logits']
            t_logits = teacher_logits.get(name)
            
            if t_logits is not None:
                # Interpolate teacher logits spatial size to match student (15x15) if necessary
                if t_logits.shape[-2:] != s_logits.shape[-2:]:
                    t_logits = torch.nn.functional.interpolate(t_logits, size=s_logits.shape[-2:], mode='bilinear', align_corners=False)
                
                loss_dkd = self.dkd(s_logits, t_logits, gt_mask)
            else:
                loss_dkd = 0.0
                
            # Combine individual teacher loss
            teacher_losses.append(loss_tad + loss_dkd)
            
        # 4. AMTW: combine all teachers
        if len(teacher_losses) > 0:
            stacked_losses = torch.stack(teacher_losses)
            total_distill = self.amtw(stacked_losses)
        else:
            total_distill = torch.tensor(0.0, device=gt_mask.device, requires_grad=True)
            
        return total_distill
