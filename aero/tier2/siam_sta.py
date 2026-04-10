import torch
import torch.nn as nn

class SiamSTAGate(nn.Module):
    """
    SiamSTA: Siamese Spatio-Temporal Attention.
    Accepts the hidden state (h_t) from the Tier 3 CfC-LNN physics model
    and projects it into a spatial attention mask to modulate the Tier 2
    student's search features before Depthwise Cross-Correlation.
    
    If Tier 3 is disabled or it's the first frame (h_prev = zeros),
    the sigmoid produces ~0.5 universally, acting as a safe identity-like pass.
    """
    def __init__(self, h_dim=128, spatial_h=21, spatial_w=21):
        super().__init__()
        self.H = spatial_h
        self.W = spatial_w
        
        # Project hidden state to H x W spatial mask
        self.proj = nn.Linear(h_dim, spatial_h * spatial_w)
        
    def forward(self, h_prev, search_features):
        """
        Args:
            h_prev (Tensor): (B, 128) hidden state from Tier 3
            search_features (Tensor): (B, 128, 21, 21) from backbone
            
        Returns:
            Tensor: (B, 128, 21, 21) attention-modulated search features
        """
        B = search_features.size(0)
        
        if h_prev is None:
            return search_features
            
        # 1. Project h_prev to spatial mask
        attn_logits = self.proj(h_prev)  # (B, 21*21)
        
        # 2. Reshape and sigmoid
        attn_mask = torch.sigmoid(attn_logits)  # Values in (0, 1)
        attn_mask = attn_mask.view(B, 1, self.H, self.W)  # (B, 1, 21, 21)
        
        # 3. Apply attention via multiplication
        # The mask broadcast-multiplies across the 128 channels
        gated_features = search_features * attn_mask
        
        return gated_features
