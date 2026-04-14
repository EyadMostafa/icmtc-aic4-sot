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