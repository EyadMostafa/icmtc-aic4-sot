import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
import argparse

from aero.tier2.student import StudentTracker
from aero.training.losses import TaskLossManager
from aero.distillation.distill_wrapper import DistillationWrapper
from aero.data.tracking_dataset import MockUAVDataset
from aero.config import BudgetConfig

def parse_args():
    parser = argparse.ArgumentParser(description="Tier 2 Student Full Training/Distillation loop.")
    parser.add_argument("--epochs", type=int, default=10, help="Total epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device to use")
    parser.add_argument("--use_amp", action="store_true", help="Enable Automatic Mixed Precision (AMP)")
    return parser.parse_args()

def main():
    args = parse_args()
    device = torch.device(args.device)
    print(f"Initializing Tier 2 Student Training on {device} (AMP: {args.use_amp})...")
    
    # 1. Initialize Student Architecture
    student = StudentTracker().to(device)
    student.train()
    
    # 2. Setup Dataloader
    # In full production, swap MockUAVDataset with standard UAVTrackingDataset pointing to data_dir
    dataset = MockUAVDataset(num_samples=1000)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    print(f"Dataset Size: {len(dataset)} | Iterations per epoch: {len(dataloader)}")
    
    # 3. Setup Distillation Engine & Task Manager
    task_loss_manager = TaskLossManager()
    distiller = DistillationWrapper(teacher_channels_dict={"t1_backbone": 128}).to(device)

    optimizer = torch.optim.AdamW(
        list(student.parameters()) + list(distiller.parameters()), 
        lr=1e-4, weight_decay=1e-4
    )
    
    scaler = torch.cuda.amp.GradScaler(enabled=args.use_amp)
    
    for epoch in range(1, args.epochs + 1):
        pbar = tqdm(dataloader, desc=f"Epoch {epoch}/{args.epochs}", leave=False)
        epoch_loss = 0.0
        
        for batch_idx, batch in enumerate(pbar):
            # Move data to target device
            search = batch["search_s2d"].to(device)
            template = batch["template_s2d"].to(device)
            gt_cls = batch["gt_cls"].to(device)
            gt_reg = batch["gt_reg"].to(device)
            gt_iou = batch["gt_iou"].to(device)
            gt_mask = batch["gt_mask"].to(device)
            
            # Dummy hidden state from CfC layer (from Tier 3)
            # Tier 3 uses sequence state. Frame 1 defaults to 0s.
            h_prev = torch.zeros(search.shape[0], 128, device=device)
            
            optimizer.zero_grad(set_to_none=True)
            
            with torch.cuda.amp.autocast(enabled=args.use_amp):
                # Teacher Initialization Placeholders (Waiting for Tier 1 integration)
                # These will be dictionaries of model output tensors from teacher nodes.
                teacher_features = {
                    "t1_backbone": torch.randn(search.shape[0], 128, 21, 21, device=device) # mock teacher (backbone is 21x21)
                }
                teacher_logits = {
                    "t1_backbone": torch.randn(search.shape[0], 1, 15, 15, device=device) # mock teacher cls
                }
                teacher_probs = {
                    "t1_backbone": torch.rand(search.shape[0], 1, 15, 15, device=device) # mock teacher spatial prob
                }
                
                # Forward Pass (Student)
                # Phase 1: Initialize template
                student.initialize(template)
                
                # Phase 2: Track search
                corr_map, lrtb, cls_out, ctr_logits, iou_score, reid_embed, _ = student(search, h_prev)
                
                # Extract intermediate spatial activations for Distillation
                student_features = {
                    "search_backbone_feat": student._hooks.get('search_backbone_feat', torch.zeros_like(search)),
                    "corr_feat": student._hooks.get('corr_feat', corr_map),
                    "cls_logits": student._hooks.get('cls_logits', cls_out),
                    "reid_embed": student._hooks.get('reid_embed', reid_embed),  # (B, 128) L2-normalised
                }
                
                # Distillation Calculation
                distill_loss = distiller.compute_distill_loss(
                    student_hooks=student_features,
                    teacher_features=teacher_features,
                    teacher_logits=teacher_logits,
                    gt_mask=gt_mask,
                    teacher_probs=teacher_probs
                )
                
                # Task Loss Calculation
                preds = (cls_out, lrtb, ctr_logits, iou_score)
                targets = (gt_cls, gt_reg, gt_mask, gt_iou)
                
                task_loss, task_breakdown = task_loss_manager(preds, targets)
                
                # Combine losses (the wrapper prog_loss handles alpha internally if requested, 
                # but currently we add them manually with constant weight 1.0)
                L_total = task_loss + distill_loss
            
            # Use AMP properly if enabled
            scaler.scale(L_total).backward()
            scaler.step(optimizer)
            scaler.update()
            
            epoch_loss += L_total.item()
            
            pbar.set_postfix({'Task L': f"{task_loss.item():.3f}", 'Dist L': f"{distill_loss.item():.3f}", 'Tot L': f"{L_total.item():.3f}"})
            
        print(f"Epoch {epoch} | Avg Loss: {epoch_loss/len(dataloader):.4f}")
        
    print("[Success] Reached the end of Tier 2 initial training phase verification!")

if __name__ == "__main__":
    main()
