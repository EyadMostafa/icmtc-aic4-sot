import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from aero.tier2.student import StudentTracker
from aero.training.losses import TaskLossManager
from aero.config import BudgetConfig

class DummyDataset(torch.utils.data.Dataset):
    """
    Dummy dataset to allow standalone testing.
    In reality, replace this with the MTC-AIC4 tracking dataset.
    """
    def __init__(self, num_samples=100):
        self.num_samples = num_samples

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # 12-channel: RGB(3) + Depth(3) + Thermal(3) + Event(3)
        search = torch.randn(12, 128, 128)
        template = torch.randn(12, 64, 64)
        
        # Ground truth structures
        gt_cls = torch.zeros(1, 15, 15)
        # Randomly set center as target for dummy
        gt_cls[0, 6:9, 6:9] = 1.0
        
        gt_weight_map = gt_cls.clone() # Use cls target as foreground weight
        gt_lrtb_target = torch.rand(4, 15, 15) * 10
        gt_iou = torch.rand(1) # simple scalar score

        batch = {
            'search': search,
            'template': template,
            'gt_cls': gt_cls,
            'gt_weight_map': gt_weight_map,
            'gt_lrtb_target': gt_lrtb_target,
            'gt_iou': gt_iou,
        }
        return batch

def train_standalone_student(num_epochs=2, batch_size=4, device='cuda' if torch.cuda.is_available() else 'cpu'):
    print(f"--- Starting Standalone Student Training on {device} ---")
    
    # 1. Initialize Network
    student = StudentTracker().to(device)
    
    # Check budget
    total_params = sum(p.numel() for p in student.parameters() if p.requires_grad)
    print(f"Student Params: {total_params:,} (Budget: {BudgetConfig.MAX_PARAMS:,})")
    
    # 2. Dataset and Loader
    dataset = DummyDataset(num_samples=40)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # 3. Optimizer and Losses
    optimizer = optim.AdamW(student.parameters(), lr=1e-4, weight_decay=1e-4)
    task_losses = TaskLossManager()

    # 4. Training Loop
    student.train()
    
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        for i, batch in enumerate(loader):
            search = batch['search'].to(device)
            template = batch['template'].to(device)
            gt_cls = batch['gt_cls'].to(device)
            gt_weight_map = batch['gt_weight_map'].to(device)
            gt_bounds_target = batch['gt_lrtb_target'].to(device)
            gt_iou = batch['gt_iou'].to(device)
            
            optimizer.zero_grad()
            
            # Initialize template branch (usually done once per track, but we do it per batch during training)
            student.initialize(template)
            
            # For simplicity, initialized h_prev as zeros for training batch
            B = search.size(0)
            h_prev = torch.zeros(B, 128, device=device)
            
            # Forward pass
            corr_feat, lrtb, cls, ctr, iou, reid_embed, f_max = student(search, h_prev)
            
            # Compute Task Loss
            preds = (cls, lrtb, ctr, iou.view(-1))
            targets = (gt_cls, gt_bounds_target, gt_weight_map, gt_iou.view(-1))
            
            total_loss, loss_dict = task_losses(preds, targets)
            
            total_loss.backward()
            optimizer.step()
            
            epoch_loss += total_loss.item()
            
            print(f"Epoch [{epoch+1}/{num_epochs}], Step [{i+1}/{len(loader)}], Loss: {total_loss.item():.4f}")
            
        print(f"--> Epoch {epoch+1} Average Loss: {epoch_loss/len(loader):.4f}")

    print("--- Training Complete ---")

if __name__ == '__main__':
    train_standalone_student()
