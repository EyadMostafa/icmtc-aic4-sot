import torch

class ProgressiveLossScheduler:
    """
    ProgLoss 4-Phase Curriculum.
    Dynamically adjusts the weight alpha (task loss) vs 1-alpha (distillation loss).
    
    Phases:
    1: Foundation (Epochs 0-10): heavy distillation, alpha = 0.1
    2: Domain Adapt (Epochs 10-25): alpha = 0.3
    3: Physics (Epochs 25-40): alpha = 0.5 -> 0.7 -> 0.95 (gradual shift)
    """
    def __init__(self, total_epochs=40):
        self.total_epochs = total_epochs

    def get_alpha(self, epoch: int) -> float:
        """ Returns the alpha weight (task loss scale) for the current epoch. """
        if epoch < 10:
            return 0.1
        elif epoch < 25:
            return 0.3
        elif epoch < 30:
            return 0.5
        elif epoch < 35:
            return 0.7
        else:
            # Final epochs: near-pure task loss
            return 0.95
