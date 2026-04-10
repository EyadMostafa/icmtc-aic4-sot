import torch
import torch.nn as nn

class IoUHead(nn.Module):
    """
    IoU prediction head with SENet channel recalibration.
    Estimates the expected IoU of the predicted bounding box, 
    used by Tier 4 (Safety-Pin) for reliability gating.
    """
    def __init__(self, in_channels=128):
        super().__init__()
        
        # SE Block for channel recalibration
        # Reduces dimension by ratio 16 (128 -> 8 -> 128)
        self.se_reduce = nn.Linear(in_channels, in_channels // 16)
        self.se_relu = nn.ReLU(inplace=True)
        self.se_expand = nn.Linear(in_channels // 16, in_channels)
        self.se_sigmoid = nn.Sigmoid()
        
        # MLP for final IoU prediction (in [0, 1])
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, in_channels // 2),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // 2, 1),
            nn.Sigmoid()  # Force to [0, 1] range for IoU
        )

    def forward(self, corr_features):
        """
        Args:
            corr_features (Tensor): (B, 128, 15, 15) correlation map
            
        Returns:
            Tensor: (B, 1) scalar predicted IoU
        """
        # 1. Global Average Pooling (GAP)
        B, C, H, W = corr_features.shape
        x = corr_features.view(B, C, -1).mean(dim=2)  # (B, 128)
        
        # 2. SE Block channel attention
        se_weight = self.se_reduce(x)
        se_weight = self.se_relu(se_weight)
        se_weight = self.se_expand(se_weight)
        se_weight = self.se_sigmoid(se_weight)
        
        # Combine (Re-scale)
        x = x * se_weight
        
        # 3. Predict IoU
        iou_score = self.mlp(x)  # (B, 1)
        
        return iou_score
