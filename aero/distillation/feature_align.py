import torch
import torch.nn as nn

class ChannelShuffleAlignment(nn.Module):
    """
    Adapter that aligns the dimensionality of student features to match 
    teacher/assistant features for knowledge distillation.
    Because the Assistant is larger (e.g. 15M vs 3.8M), its features may have 
    more channels (e.g. 256 or 512). This 1x1 conv projects student features up.
    """
    def __init__(self, student_channels=128, teacher_channels=256):
        super().__init__()
        self.align = nn.Sequential(
            nn.Conv2d(student_channels, teacher_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(teacher_channels),
            nn.Hardswish(inplace=True)
        )

    def forward(self, student_feat, teacher_feat=None):
        """
        Projects student features. 
        If teacher_feat is provided, optionally verifies shape matching.
        """
        aligned_feat = self.align(student_feat)
        
        if teacher_feat is not None:
            assert aligned_feat.shape == teacher_feat.shape, \
                f"Shape mismatch after alignment: Student {aligned_feat.shape} vs Teacher {teacher_feat.shape}"
                
        return aligned_feat
