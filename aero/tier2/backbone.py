import torch
import torch.nn as nn
import timm

from aero.tier2.mqa import MobileMQA

class MobileNetV4Backbone(nn.Module):
    """
    MobileNetV4-Small feature extractor for Siam-MobileNetV4-Hybrid.
    Modifies the stem to accept 12-channel input (RGB+Depth+Thermal+Event).
    Uses Stage 1 features and adapts them to exactly 128x21x21 (search) 
    and 128x7x7 (template) to satisfy the Tier 2 architecture contracts.
    """
    def __init__(self, in_channels=12, feature_dim=128):
        super().__init__()
        
        # 1. Load MobileNetV4-Small (features only)
        # Using the standard timm model
        self.mnv4 = timm.create_model('mobilenetv4_conv_small.e2400_r224_in1k', 
                                      pretrained=True, features_only=True)
        
        # 2. Modify stem to accept 12 channels instead of 3
        # The stem in MobileNetV4 typically starts with a Conv2d(3, 32, 3, stride=2)
        # We replace the first conv layer. We maintain the original weights for the first 3 channels 
        # (for pre-trained RGB transfer), and initialize the rest as zeros/small random.
        original_conv = self.mnv4.conv_stem
        new_conv = nn.Conv2d(in_channels, original_conv.out_channels, 
                             kernel_size=original_conv.kernel_size, 
                             stride=original_conv.stride, 
                             padding=original_conv.padding, 
                             bias=original_conv.bias is not None)
        
        # Weight initialization strategy for replacing the stem
        with torch.no_grad():
            new_conv.weight[:, :3, :, :] = original_conv.weight.clone()
            if in_channels > 3:
                # Initialize remaining channels with Kaiming normal
                nn.init.kaiming_normal_(new_conv.weight[:, 3:, :, :], mode='fan_out', nonlinearity='relu')
        
        self.mnv4.conv_stem = new_conv
        
        # 3. Understand feature shapes (for 128x128 search input)
        # Stage 0: 64x64
        # Stage 1: 32x32 (32 channels)
        # We will extract Stage 1 because we need 21x21 spatial, which fits well within 32x32.
        
        self.stage_to_extract = 1
        stage_1_channels = 32
        
        # 4. Adaptive Feature Adapters
        # Forces exactly (21,21) for search branch and (7,7) for template branch
        # Then transforms from stage_1_channels (32) to desired feature_dim (128)
        self.channel_proj = nn.Sequential(
            nn.Conv2d(stage_1_channels, feature_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(feature_dim),
            nn.Hardswish(inplace=True)
        )

        self.search_pool = nn.AdaptiveAvgPool2d((21, 21))
        self.template_pool = nn.AdaptiveAvgPool2d((7, 7))

        # ── Mobile MQA — Architecture V2 Section 2.2 ──────────────────────
        # "Hybrid component: Mobile MQA in final two backbone stages —
        #  Transformer-level global context at CNN inference speed."
        # Applied AFTER channel projection and spatial pooling so both branches
        # have a fixed (static) token sequence size → no dynamic shapes.
        self.mqa_search   = MobileMQA(
            dim=feature_dim, num_heads=4, kv_dim=32,
            max_seq_len=441,   # 21 × 21 = 441 search tokens
        )
        self.mqa_template = MobileMQA(
            dim=feature_dim, num_heads=4, kv_dim=32,
            max_seq_len=49,    # 7 × 7  =  49 template tokens
        )

    def forward(self, x, mode='search'):
        """
        Args:
            x (Tensor): Input image tensor [B, 12, H, W]
            mode (str): 'search' or 'template'. Dictates adaptive pooling size.
        """
        # Forward through timm model and grab the required stage
        features = self.mnv4(x)
        feat = features[self.stage_to_extract]  # [B, 32, H', W']
        
        # Project channels (from 32 -> 128)
        feat = self.channel_proj(feat)
        
        # Adapt spatial dimensions
        if mode == 'search':
            feat = self.search_pool(feat)    # (B, 128, 21, 21)
            feat = self.mqa_search(feat)     # Mobile MQA: global context
        elif mode == 'template':
            feat = self.template_pool(feat)  # (B, 128, 7, 7)
            feat = self.mqa_template(feat)   # Mobile MQA: global context
        else:
            raise ValueError(f"Unknown mode: {mode}")

        return feat
