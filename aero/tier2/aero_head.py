import torch
import torch.nn as nn
import math

class AeroConv(nn.Module):
    """
    Standard convolutional block for the Heads adhering to design rules:
    Conv2d -> BatchNorm2d -> Hardswish
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.Hardswish(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class ClassificationHead(nn.Module):
    def __init__(self, in_channels=128, hidden_channels=128):
        super().__init__()
        self.tower = nn.Sequential(
            AeroConv(in_channels, hidden_channels),
            AeroConv(hidden_channels, hidden_channels)
        )
        # Final output layer without BN or activation, since Loss/Loss applies Sigmoid
        self.predictor = nn.Conv2d(hidden_channels, 1, kernel_size=3, padding=1)
        
        # Focal loss initialization
        # Prior prob ~0.01 for focal loss to prevent early instability
        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        nn.init.constant_(self.predictor.bias, bias_value)
        nn.init.normal_(self.predictor.weight, std=0.01)

    def forward(self, x):
        """ Returns logits (B, 1, 15, 15) """
        return self.predictor(self.tower(x))


class RegressionHead(nn.Module):
    def __init__(self, in_channels=128, hidden_channels=128):
        super().__init__()
        self.tower = nn.Sequential(
            AeroConv(in_channels, hidden_channels),
            AeroConv(hidden_channels, hidden_channels)
        )
        self.predictor = nn.Conv2d(hidden_channels, 4, kernel_size=3, padding=1)
        
        nn.init.normal_(self.predictor.weight, std=0.01)
        nn.init.constant_(self.predictor.bias, 0.0)

    def forward(self, x):
        """ 
        Returns positive distances [l, t, r, b] across map.
        Shape: (B, 4, 15, 15). Uses exp() to ensure positive bounds.
        """
        feats = self.tower(x)
        logits = self.predictor(feats)
        # exp is applied to ensure distances are positive
        return torch.exp(logits)


class CenternessHead(nn.Module):
    def __init__(self, in_channels=128, hidden_channels=128):
        super().__init__()
        self.tower = nn.Sequential(
            AeroConv(in_channels, hidden_channels),
            AeroConv(hidden_channels, hidden_channels)
        )
        self.predictor = nn.Conv2d(hidden_channels, 1, kernel_size=3, padding=1)

    def forward(self, x):
        """ Returns logits (B, 1, 15, 15) """
        return self.predictor(self.tower(x))


class ReIDHead(nn.Module):
    """
    Identity-invariant Re-ID Projection Head — Architecture V2.0 Section 2.2.

    "Multi-task feature split: Backbone trained with Multi-Task Distillation —
     tracking head (translation-variant) + Re-ID head (identity-invariant).
     Two projection heads share backbone weights."

    This head operates on the **search backbone feature** (before cross-
    correlation) because that is a global view of the target — not a relative
    similarity map.  It produces a fixed-length L2-normalised embedding suitable
    for:
      - Cosine / Hamming Re-ID matching in Tier 4 RECOVERY state.
      - Contrastive Re-ID distillation from T1 (DINOv2, CLIP) teachers.

    Architecture (from arch v2 + standard metric-learning practice):
        GAP → Linear(128→128) → BatchNorm1d(128) → L2-normalize

    BatchNorm1d before L2-norm is the canonical "representation collapse
    prevention" trick from SimCLR / MoCo — the BN centres the embeddings so
    the normalisation sphere is well-utilised.

    Parameter cost: 128×128 + 128 BN = ~16.5 K → negligible.
    """

    def __init__(self, in_channels: int = 128, embed_dim: int = 128):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)         # (B, C, H, W) → (B, C, 1, 1)
        self.proj = nn.Linear(in_channels, embed_dim, bias=False)
        self.bn   = nn.BatchNorm1d(embed_dim)
        # Kaiming init for the projection matrix (as per MoCo convention)
        nn.init.kaiming_normal_(self.proj.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, backbone_feat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            backbone_feat (Tensor): (B, C, H, W) — backbone search feature,
                                   e.g. (B, 128, 21, 21) before DW-XCorr.
        Returns:
            Tensor: (B, embed_dim) — L2-normalised Re-ID embedding.
        """
        x = self.gap(backbone_feat).flatten(1)     # (B, C)
        x = self.proj(x)                           # (B, embed_dim)
        x = self.bn(x)                             # (B, embed_dim)
        x = torch.nn.functional.normalize(x, dim=1)  # L2 unit sphere
        return x

