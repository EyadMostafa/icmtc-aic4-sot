import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

class ModifiedECABackbone(nn.Module):
    """
    Backbone Engine: ECA-ResNet-50.
    modified via timm for dense localization and BN stability.
    """
    def __init__(self, model_name='ecaresnet50d', pretrained=True):
        super(ModifiedECABackbone, self).__init__()
        
        self.model = timm.create_model(
            model_name,
            pretrained=pretrained,
            features_only=True,     # Removes the FC layers
            out_indices=(2, 3, 4),  # Gets the 2nd, 3rd, and 4th layer
            output_stride=8         # Force Dilation to solve the Stride 32 Trap
        )
        
        # Expected: [512, 1024, 2048]
        self.num_channels = self.model.feature_info.channels()

    def freeze_bn(self):
        """
        Hard-locks all BatchNorm2d layers.
        Critical for Siamese tracking to prevent Search-region noise 
        from corrupting the Template's feature distribution.
        """
        for m in self.model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
                for param in m.parameters():
                    param.requires_grad = False

    def forward(self, x):
        """
        Returns: List[Tensor] 
        f[0]: Stride 8 (512ch)  - Edge detection
        f[1]: Stride 8 (1024ch) - Semantic/Spatial balance
        f[2]: Stride 8 (2048ch) - High-level identity
        """
        return self.model(x)


class SiamCARNeck(nn.Module):
    """
    SiamCAR Feature Fusion & Correlation Engine.
    Implements multi-level projection, 768-channel concatenation,
    and Depth-wise Cross-Correlation (DW-XCorr).
    """
    def __init__(self, in_channels=[512, 1024, 2048], out_channels=256):
        super(SiamCARNeck, self).__init__()
        
        # 1. Pre-Concatenation Projections (F3, F4, F5)
        # Each maps its respective backbone layer to a uniform 256-channel space
        self.downsample_layers = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            ) for c in in_channels
        ])

        # 2. Final Dimensionality Reduction (R*)
        # Reduces the 768-channel concatenated map back to 256
        combined_channels = out_channels * len(in_channels) # 768
        self.reduction = nn.Sequential(
            nn.Conv2d(combined_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def xcorr_depthwise(self, x, z):
        """
        Depth-wise Cross-Correlation.
        Treats each channel of the Template as a kernel for the Search map.
        """
        batch, channels, h_z, w_z = z.shape
        _, _, h_x, w_x = x.shape
        
        # Reshape Search (X) to treat the batch as groups for group-conv
        x = x.view(1, batch * channels, h_x, w_x)
        # Reshape Template (Z) to act as kernels
        z = z.view(batch * channels, 1, h_z, w_z)
        
        # Depth-wise correlation: each channel correlated independently
        response = F.conv2d(x, z, groups=batch * channels)
        
        # Reshape back to standard batch format
        return response.view(batch, channels, response.shape[-2], response.shape[-1])

    def forward(self, z_features, x_features):
        """
        Args:
            z_features: List[Tensor] from Backbone for Template
            x_features: List[Tensor] from Backbone for Search
        """
        # Step 1: Projection
        # F_i(Z) and F_i(X)
        z_proj = [layer(f) for layer, f in zip(self.downsample_layers, z_features)]
        x_proj = [layer(f) for layer, f in zip(self.downsample_layers, x_features)]

        # Step 2: Concatenation (phi)
        phi_z = torch.cat(z_proj, dim=1) # Shape: (Batch, 768, 15, 15)
        phi_x = torch.cat(x_proj, dim=1) # Shape: (Batch, 768, 31, 31)

        # We must crop phi_z from 15x15 down to the central 7x7 to yield a 25x25 response map
        crop_size = 7
        center = phi_z.size(-1) // 2
        offset = crop_size // 2
        
        # Slicing: [Batch, Channels, Y_start:Y_end, X_start:X_end]
        phi_z_cropped = phi_z[:, :, 
                              center - offset : center + offset + 1, 
                              center - offset : center + offset + 1]

        # Step 3: Depth-wise Cross-Correlation
        # 31x31 (X) correlated with 7x7 (Z) -> 25x25 Response Map
        response_map = self.xcorr_depthwise(phi_x, phi_z_cropped)

        # Step 4: Dimensionality Reduction (R*)
        # 768 -> 256
        r_star = self.reduction(response_map)

        return r_star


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

        # 1. Intermediate CNN Blocks (The Towers)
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
        out_cls = self.cls_head(cls_feat)  # Output A_cls
        out_cen = self.cen_head(cls_feat)  # Output A_cen

        # Branch 2: Regression (Parallel to Branch 1)
        reg_feat = self.reg_cnn_tower(x)
        out_reg = self.reg_head(reg_feat)  # Output A_reg
        
        # Note: Regression outputs are raw. We apply exp() or scale constraints 
        # during the loss calculation or inference phase.
        return out_cls, out_cen, out_reg