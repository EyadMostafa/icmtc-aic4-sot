import torch
import torch.nn as nn
import torch.nn.functional as F

class SiamCARHead(nn.Module):
    """
    Classification-Regression Subnetwork for SiamCAR.
    Decodes the unified response map into Cls, Centerness, and Reg outputs.
    """
    def __init__(self, in_channels=256, feat_channels=256, stacked_convs=4):
        super(SiamCARHead, self).__init__()

        # Reusable block for the Intermediate CNNs (CNN blocks)
        def build_cnn_tower(count):
            layers = []
            for i in range(count):
                layers.append(nn.Conv2d(in_channels if i == 0 else feat_channels,
                                        feat_channels, kernel_size=3, stride=1, 
                                        padding=1, bias=False))
                layers.append(nn.BatchNorm2d(feat_channels))
                layers.append(nn.ReLU(inplace=True))
            return nn.Sequential(*layers)

        # 1. Intermediate CNN Blocks
        # These deepen the receptive field before the final prediction heads
        self.cls_cnn_tower = build_cnn_tower(stacked_convs)
        self.reg_cnn_tower = build_cnn_tower(stacked_convs)

        # 2. Parallel Prediction Heads
        # Classification: Foreground vs Background (2 channels)
        self.cls_head = nn.Conv2d(feat_channels, 2, kernel_size=3, stride=1, padding=1)
        
        # Centerness: Localization quality (1 channel)
        self.cen_head = nn.Conv2d(feat_channels, 1, kernel_size=3, stride=1, padding=1)
        
        # Regression: Distances to box edges (l, t, r, b) (4 channels)
        self.reg_head = nn.Conv2d(feat_channels, 4, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        """
        Input x: Reduced Response Map R* (Batch, 256, 25, 25)
        """
        # Branch 1: Classification & Centerness
        cls_feat = self.cls_cnn_tower(x)
        out_cls = self.cls_head(cls_feat)
        out_cen = self.cen_head(cls_feat)

        # Branch 2: Regression (Parallel to Branch 1)
        reg_feat = self.reg_cnn_tower(x)
        out_reg = self.reg_head(reg_feat)
        
        return out_cls, out_cen, out_reg