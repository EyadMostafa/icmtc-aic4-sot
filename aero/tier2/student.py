import torch
import torch.nn as nn
from typing import Optional, Dict

from aero.tier2.backbone import MobileNetV4Backbone
from aero.tier2.siamese import DepthwiseCrossCorrelation
from aero.tier2.aero_head import ClassificationHead, RegressionHead, CenternessHead, ReIDHead
from aero.tier2.iou_head import IoUHead
from aero.tier2.siam_sta import SiamSTAGate
from aero.config import StudentConfig

class StudentTracker(nn.Module):
    """
    Tier 2: Siam-MobileNetV4-Hybrid (Student Model).
    
    This is the complete wrapper for the Tier 2 tracker. It is designed to be 
    "budget compliant" (< 3.8M parameters, < 6.0 GFLOPs) while still learning
    robust features through distillation.
    """
    def __init__(self, config=StudentConfig):
        super().__init__()
        
        self.config = config
        
        # 1. Backbone (Feature Extractor)
        self.backbone = MobileNetV4Backbone(
            in_channels=config.IN_CHANNELS, 
            feature_dim=config.FEATURE_DIM
        )
        
        # 2. Spatial Attention (Temporal Interface)
        self.siam_sta = SiamSTAGate(
            h_dim=128, 
            spatial_h=21, 
            spatial_w=21
        )
        
        # 3. Depthwise Cross-Correlation
        self.xcorr = DepthwiseCrossCorrelation(
            in_channels=config.FEATURE_DIM,
            out_channels=config.FEATURE_DIM
        )
        
        # 4. Tracking Heads
        self.cls_head  = ClassificationHead(config.FEATURE_DIM, 128)
        self.reg_head  = RegressionHead(config.FEATURE_DIM, 128)
        self.ctr_head  = CenternessHead(config.FEATURE_DIM, 128)
        self.iou_head  = IoUHead(config.FEATURE_DIM)

        # 5. Re-ID Projection Head — Architecture V2.0 Section 2.2
        # Identity-invariant embedding for Tier 4 RECOVERY Re-ID and
        # Contrastive distillation from DINOv2/CLIP teacher outputs.
        self.reid_head = ReIDHead(in_channels=config.FEATURE_DIM, embed_dim=128)
        
        # State: Store template kernel computation
        self.template_kernel = None

        # State: Expose forward hooks for distillation
        # Our Distillation Interface will read from here.
        self._hooks = {
            'search_backbone_feat': None,  # (B, 128, 21, 21)
            'corr_feat': None,             # (B, 128, 15, 15)
            'cls_logits': None,            # (B, 1, 15, 15)
            'reid_embed': None,            # (B, 128) — L2-normalised Re-ID
        }

    def initialize(self, template_s2d: torch.Tensor):
        """
        Called once on Frame 1. 
        Extracts and stores the (B, 128, 7, 7) template kernel.
        """
        self.template_kernel = self.backbone(template_s2d, mode='template')
        
    def reset(self):
        """ Clears stored template (e.g., when sequence ends). """
        self.template_kernel = None
        self._hooks = {k: None for k in self._hooks}

    def forward(self, search_s2d: torch.Tensor, h_prev: Optional[torch.Tensor] = None, template_s2d: Optional[torch.Tensor] = None):
        """
        Main tracking step.
        If template_s2d is provided (e.g. during training), it computes the template on the fly.
        During inference, use `.initialize()` once, then `.forward(search_s2d)`
        
        Returns:
            corr_map    : (B, 1, 15, 15) - unused but in contract, we return the 128-ch map for generic use if needed
            lrtb        : (B, 4, 15, 15)
            cls_logits  : (B, 1, 15, 15)
            iou_score   : (B, 1)
            f_max       : scalar max confidence (not computed here to save budget, tier 4 does it, but we return mock)
        """
        # 1. Template
        if template_s2d is not None:
            kernel = self.backbone(template_s2d, mode='template')
        else:
            if self.template_kernel is None:
                raise RuntimeError("Must call .initialize() before .forward() or provide template_s2d.")
            kernel = self.template_kernel
            
        # 2. Search
        search_feat = self.backbone(search_s2d, mode='search')
        self._hooks['search_backbone_feat'] = search_feat
        
        # 3. SiamSTA Gate (Temporal Physics influence)
        if h_prev is not None:
            search_feat = self.siam_sta(h_prev, search_feat)
            
        # 4. Cross-Correlation
        corr_feat = self.xcorr(search_feat, kernel)
        self._hooks['corr_feat'] = corr_feat

        # 5. Task Heads
        cls_logits = self.cls_head(corr_feat)
        self._hooks['cls_logits'] = cls_logits

        lrtb        = self.reg_head(corr_feat)
        ctr_logits  = self.ctr_head(corr_feat)
        iou_score   = self.iou_head(corr_feat)

        # 6. Re-ID Head — runs on search_backbone_feat (before XCorr)
        # Produces an identity-invariant L2-normalised embedding (B, 128)
        # used by Tier 4 Contrastive Verifier during RECOVERY state.
        reid_embed = self.reid_head(self._hooks['search_backbone_feat'])
        self._hooks['reid_embed'] = reid_embed

        # M5 Contract: returning (corr_map, lrtb, cls, ctr, iou_score, reid_embed, f_max)
        # We return the raw map and let Tier 4 compute f_max. We just return a mock f_max = 0.0 here
        # or the caller can compute it via cls_logits.max().
        f_max = 0.0

        return corr_feat, lrtb, cls_logits, ctr_logits, iou_score, reid_embed, f_max

    def get_distillation_hooks(self) -> Dict[str, torch.Tensor]:
        """ Returns the intermediate layers needed for knowledge distillation. """
        return self._hooks
