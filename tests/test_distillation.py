import torch
import pytest

from aero.distillation.distill_wrapper import DistillationWrapper

def test_distillation_pipeline():
    """ Tests the DistillationWrapper with mock teacher inputs. """
    B = 2
    student_channels = 128
    
    teacher_channels = {
        'dino': 384,
        'mixformer': 256
    }
    
    wrapper = DistillationWrapper(student_channels, teacher_channels)
    
    # Mock student outputs
    student_hooks = {
        'search_backbone_feat': torch.randn(B, 128, 21, 21),
        'corr_feat': torch.randn(B, 128, 15, 15),
        'cls_logits': torch.randn(B, 1, 15, 15)
    }
    
    # Mock teacher 1: DINO
    dino_feat = torch.randn(B, 384, 21, 21)
    dino_logits = torch.randn(B, 1, 15, 15)
    dino_probs = torch.sigmoid(dino_logits)
    
    # Mock teacher 2: MixFormer
    mf_feat = torch.randn(B, 256, 21, 21)
    mf_logits = torch.randn(B, 1, 15, 15)
    mf_probs = torch.sigmoid(mf_logits)
    
    teacher_features = {'dino': dino_feat, 'mixformer': mf_feat}
    teacher_logits = {'dino': dino_logits, 'mixformer': mf_logits}
    teacher_probs = {'dino': dino_probs, 'mixformer': mf_probs}
    
    # Mock ground truth segmentation mask
    gt_mask = torch.zeros(B, 1, 15, 15)
    gt_mask[:, :, 5:9, 5:9] = 1.0  # arbitrary center target
    
    loss = wrapper.compute_distill_loss(
        student_hooks=student_hooks,
        teacher_features=teacher_features,
        teacher_logits=teacher_logits,
        gt_mask=gt_mask,
        teacher_probs=teacher_probs
    )
    
    assert loss.dim() == 0, "Loss should be a scalar"
    assert loss.requires_grad, "Loss must require gradients"
    print(f"Distillation Loss computed successfully: {loss.item()}")
