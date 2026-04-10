import torch
import torch.nn as nn
import torch.nn.functional as F

class DepthwiseCrossCorrelation(nn.Module):
    """
    Depthwise Cross-Correlation (DW-XCorr) for Siam-MobileNetV4-Hybrid.
    Computes a correlation map between the search region features and the template kernel.
    Groups are set to the feature dimension (128) for depthwise correlation,
    making it extremely efficient (MobileNet-style).
    Includes a 1x1 conv projection to compress 128 correlated planes into a single 
    response map (15x15x1), or we maintain 128 and project it. Wait, the Tracking Heads 
    usually expect the 128-channel correlation map!
    Let's output the full 128-channel correlation map to feed into the 3 Parallel heads.
    """
    def __init__(self, in_channels=128, out_channels=128):
        super().__init__()
        # We can add an optional linear projection after Xcorr if needed,
        # but pure DW-Xcorr just acts as a grouped convolution.
        # SiamFC++ uses a channel-wise projection or just feeds it straight.
        # We will keep it as 128 channels out.
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.Hardswish(inplace=True)
        )

    def forward(self, search_feat, template_kernel):
        """
        Args:
            search_feat (Tensor): (B, 128, 21, 21)
            template_kernel (Tensor): (B, 128, 7, 7)
            
        Returns:
            Tensor: (B, 128, 15, 15) correlation feature map.
        """
        B, C, H, W = search_feat.shape
        _, _, kH, kW = template_kernel.shape
        
        # We need to compute grouped conv. F.conv2d expects:
        # input: (B, C, H, W)
        # weight: (C_out, C_in/groups, kH, kW) 
        # But here each batch element has its OWN kernel.
        # To do batch-wise grouped conv efficiently in PyTorch without a loop:
        # We flatten the batch dimension into the channel dimension for both.
        
        # Reshape search: (1, B*C, H, W)
        search_feat = search_feat.view(1, B * C, H, W)
        
        # Reshape template: (B*C, 1, kH, kW)
        template_kernel = template_kernel.view(B * C, 1, kH, kW)
        
        # Perform DW-Conv. Groups = B*C.
        corr = F.conv2d(search_feat, template_kernel, groups=B * C)
        
        # Reshape back to (B, C, H_out, W_out)
        corrH, corrW = corr.shape[2:]
        corr = corr.view(B, C, corrH, corrW)
        
        # Project
        corr = self.proj(corr)
        return corr
