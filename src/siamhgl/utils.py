import math
import os
import shutil

import torch
import torch.nn as nn
from torch.amp import autocast, GradScaler
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

def build_a100_dataloader(dataset, batch_size=128, num_workers=8):
    """
    Configured to prevent CPU bottlenecking.
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers, # Dedicate CPU cores to image decoding
        pin_memory=True,      # Locks pageable RAM forfast PCI-e transfers
        prefetch_factor=4,    # CPUs prepare 4 batches in advance
        drop_last=True        # Prevents BN instability on a partial final batch
    )

def train_epoch(model, dataloader, target_generator, criterion, optimizer, scaler, device, epoch):
    model.train()
    model.backbone.freeze_bn() 
    
    total_loss = 0.0
    
    for batch_idx, batch in enumerate(dataloader):
        template = batch['template'].to(device, non_blocking=True)
        search = batch['search'].to(device, non_blocking=True)
        search_bbox = batch['search_bbox'].to(device, non_blocking=True)
        
        labels, reg_targets, cen_targets = target_generator(search_bbox)
        
        optimizer.zero_grad(set_to_none=True)
        
        with autocast(device_type='cuda', dtype=torch.float16):
            out_cls, out_cen, out_reg = model(template, search)
            
            loss_dict = criterion(
                out_cls, out_cen, out_reg, 
                labels, reg_targets, cen_targets
            )
            loss = loss_dict['total_loss']
        
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        
        scaler.step(optimizer)
        scaler.update()
        
        total_loss += loss.item()
        
        if batch_idx % 50 == 0:
            print(f"Epoch {epoch} | Batch {batch_idx}/{len(dataloader)} | "
                  f"Loss: {loss.item():.4f} | "
                  f"Cls: {loss_dict['loss_cls'].item():.4f} | "
                  f"Reg: {loss_dict['loss_reg'].item():.4f}")

    return total_loss / len(dataloader)

@torch.no_grad()
def validate_epoch(model, dataloader, target_generator, criterion, device):
    model.eval()
    val_loss = 0.0
    num_batches = len(dataloader)

    for batch in dataloader:
        template = batch['template'].to(device, non_blocking=True)
        search = batch['search'].to(device, non_blocking=True)
        search_bbox = batch['search_bbox'].to(device, non_blocking=True)

        labels, reg_targets, cen_targets = target_generator(search_bbox)

        with autocast(device_type='cuda', dtype=torch.float16):
            out_cls, out_cen, out_reg = model(template, search)
            loss_dict = criterion(out_cls, out_cen, out_reg, labels, reg_targets, cen_targets)
            loss = loss_dict['total_loss']

        val_loss += loss.item()

    return val_loss / num_batches

def get_lr_multiplier(epoch, warmup_epochs=5, total_epochs=50, min_lr_mult=0.01):
    """
    Exact Clamped Cosine Decay Schedule logic.
    """
    if epoch <= warmup_epochs:
        return max(0.001, epoch / warmup_epochs)
    else:
        # Progress from 0.0 to 1.0
        progress = (epoch - warmup_epochs) / (total_epochs - warmup_epochs)
        progress = min(1.0, progress) 
        # Cosine math: 0.01 floor, 1.0 ceiling
        return min_lr_mult + 0.5 * (1.0 - min_lr_mult) * (1 + math.cos(math.pi * progress))
    

def main_training_loop(
    model,
    train_loader,
    val_loader,
    target_generator,
    criterion,
    optimizer,
    scaler,
    device,
    # Reusability Parameters
    phase_name,
    base_drive_dir="/content/drive/MyDrive/SiamHGL",
    local_dir="/content",
    # Hyperparameters
    epochs=100,
    warmup=10,
    patience=12,
    sync_frequency=2,
    # State
    start_epoch=0,
    best_val_loss=float('inf'),
    enable_early_stopping=False
):
    drive_ckpt_dir = os.path.join(base_drive_dir, "checkpoints", phase_name)
    drive_log_dir = os.path.join(base_drive_dir, "runs", phase_name)
    
    local_ckpt_dir = os.path.join(local_dir, "checkpoints")
    local_log_dir = os.path.join(local_dir, "runs", phase_name)
    
    for d in [drive_ckpt_dir, drive_log_dir, local_ckpt_dir, local_log_dir]:
        os.makedirs(d, exist_ok=True)
    
    epochs_without_improvement = 0
    writer = SummaryWriter(log_dir=local_log_dir)
    
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, 
        lr_lambda=lambda e: get_lr_multiplier(e + 1, warmup_epochs=warmup, total_epochs=epochs),
        last_epoch=start_epoch if start_epoch > 0 else -1
    )

    print(f"Launching SiamCAR: {phase_name.upper()}")
    print(f"Settings: Epochs={epochs} | Warmup={warmup} | Sync={sync_frequency}")

    for epoch in range(start_epoch + 1, epochs + 1):
        
        train_loss = train_epoch(model, train_loader, target_generator, criterion, optimizer, scaler, device, epoch)
        val_loss = validate_epoch(model, val_loader, target_generator, criterion, device)
        
        current_lr = optimizer.param_groups[0]['lr']
        scheduler.step()
        
        writer.add_scalar('Loss/Train', train_loss, epoch)
        writer.add_scalar('Loss/Validation', val_loss, epoch)
        writer.add_scalar('Optimization/Learning_Rate', current_lr, epoch)
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scaler_state_dict': scaler.state_dict(),
            'val_loss': val_loss,
            'train_loss': train_loss,
            'best_val_loss': best_val_loss,
            'phase': phase_name
        }
        
        local_last_path = os.path.join(local_ckpt_dir, "siamcar_last.pth")
        torch.save(checkpoint, local_last_path)
        
        print(f"Ep {epoch}/{epochs} | Loss: T={train_loss:.4f} V={val_loss:.4f} | LR: {current_lr:.2e}")

        # 5. Best Model Logic & Drive Sync
        if val_loss < best_val_loss:
            print(f"New Best: {best_val_loss:.4f} -> {val_loss:.4f}. Syncing Drive.")
            best_val_loss = val_loss
            epochs_without_improvement = 0
            
            local_best_path = os.path.join(local_ckpt_dir, "siamcar_best.pth")
            torch.save(checkpoint, local_best_path)
            shutil.copy(local_best_path, os.path.join(drive_ckpt_dir, "siamcar_best.pth"))
        else:
            epochs_without_improvement += 1
            if enable_early_stopping:
                print(f"No improvement. Patience: {epochs_without_improvement}/{patience}")
                if epochs_without_improvement >= patience:
                    print(f"Early Stopping Triggered at Epoch {epoch}")
                    break

        if epoch % sync_frequency == 0 or epoch == epochs:
            shutil.copy(local_last_path, os.path.join(drive_ckpt_dir, "siamcar_last.pth"))
            shutil.copytree(local_log_dir, drive_log_dir, dirs_exist_ok=True)

    writer.close()
    print(f"{phase_name.upper()} Complete.")
    return best_val_loss