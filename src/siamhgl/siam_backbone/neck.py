import torch
import torch.nn as nn
import torch.nn.functional as F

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

    def forward(self, z_features, x_features=None):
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