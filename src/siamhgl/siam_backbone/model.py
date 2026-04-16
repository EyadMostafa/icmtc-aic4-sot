import torch.nn as nn

from src.siamhgl.siam_backbone.ecanet import ModifiedECABackbone
from src.siamhgl.siam_backbone.neck import SiamCARNeck
from src.siamhgl.siam_backbone.head import SiamCARHead
from src.siamhgl.siam_backbone.loss import SiamCARLoss

class SiamCAR(nn.Module):
    def __init__(self):
        super(SiamCAR, self).__init__()

        self.backbone = ModifiedECABackbone()
        
        self.neck = SiamCARNeck(in_channels=self.backbone.num_channels)
        
        self.head = SiamCARHead(in_channels=256)

    def forward(self, template, search):
        """
        template: [Batch, 3, 127, 127]
        search:   [Batch, 3, 255, 255]
        """
        # Shared Backbone Extraction
        # Returns List of [Stride 8, Stride 8, Stride 8] tensors
        z_feats = self.backbone(template)
        x_feats = self.backbone(search)

        # Multi-level Fusion & DW-Cross-Correlation
        # Returns the Reduced Response Map R* [Batch, 256, 25, 25]
        response_map = self.neck(z_feats, x_feats)

        # Classification, Regression, and Centerness
        # Returns the 3 final prediction maps
        out_cls, out_cen, out_reg = self.head(response_map)

        return out_cls, out_cen, out_reg