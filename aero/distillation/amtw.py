import torch
import torch.nn as nn

class AdaptiveMultiTeacherWeighting(nn.Module):
    """
    Adaptive Multi-Teacher Weighting (AMTW) utilizing Uncertainty-Weighted Loss.
    
    Dynamically balances the distillation loss from multiple teachers 
    (e.g., DINOv2, CLIP, MixFormer, Assistant) by learning their homoscedastic uncertainty.
    
    L = sum_i( 1/(2 * sigma_i^2) * L_i + log(sigma_i) )
    """
    def __init__(self, num_teachers: int, init_sigma=1.0):
        super().__init__()
        # Initialize with log variance. 2*log(sigma) = log(sigma^2)
        # We parameterize by log_vars to ensure strictly positive variance 
        # and numerical stability.
        # Initial sigma of 1.0 -> log_var = 0.0
        init_log_var = 2.0 * torch.log(torch.tensor(init_sigma))
        self.log_vars = nn.Parameter(torch.ones(num_teachers) * init_log_var)
        self.num_teachers = num_teachers

    def forward(self, losses: torch.Tensor) -> torch.Tensor:
        """
        Args:
            losses (Tensor): (num_teachers,) flat tensor of scalar losses 
                             from each active teacher/assistant.
                             
        Returns:
            Tensor: scalar combined loss
        """
        assert losses.size(0) == self.num_teachers, \
            f"Expected {self.num_teachers} losses, got {losses.size(0)}"
            
        precision = torch.exp(-self.log_vars)  # 1 / (sigma^2)
        
        # UWL formula: 0.5 * precision * loss + 0.5 * log_var
        # Removing the 0.5 constant doesn't affect gradients relative to each other,
        # but matching standard formula exactly:
        weighted_losses = 0.5 * precision * losses + 0.5 * self.log_vars
        
        total_loss = weighted_losses.sum()
        
        return total_loss
