import torch
from torch.utils.data import Dataset
import numpy as np

class BaseTrackingDataset(Dataset):
    """
    Base class for Tracking Datasets.
    Designed for inputs with (B, 12, H, W) for multi-modal (RGB+D+T+E).
    Produces template (12, 64, 64) and search (12, 128, 128) crops,
    as well as target maps (15, 15) for classification and regression.
    """
    def __init__(self, data_dir, max_frame_gap=50, transform=None):
        self.data_dir = data_dir
        self.max_frame_gap = max_frame_gap
        self.transform = transform
        self.output_stride = 128 / 15  # Mapping from 128x128 input to 15x15 output map

    def generate_target_maps(self, gt_bbox):
        """
        Generates classification, regression, and IoU target maps for a given ground
        truth bounding box relative to the 128x128 search region.
        
        Args:
            gt_bbox: [cx, cy, w, h] of target in 128x128 coordinates (pixels).
            
        Returns:
            cls_map: (1, 15, 15) Target presence
            reg_map: (4, 15, 15) LRTB regression values
            iou_map: (1, 15, 15) Pseudo IoU targets or mask (1 for fg, 0 for bg)
        """
        cx, cy, w, h = gt_bbox
        
        # Initialize 15x15 maps
        cls_map = torch.zeros(1, 15, 15, dtype=torch.float32)
        reg_map = torch.zeros(4, 15, 15, dtype=torch.float32)
        iou_map = torch.zeros(1, 15, 15, dtype=torch.float32)
        
        # Center cell
        center_x = int(cx / self.output_stride)
        center_y = int(cy / self.output_stride)
        
        # Define foreground threshold: within r=1 cell from center
        r = 1
        for y in range(max(0, center_y-r), min(15, center_y+r+1)):
            for x in range(max(0, center_x-r), min(15, center_x+r+1)):
                cls_map[0, y, x] = 1.0
                iou_map[0, y, x] = 1.0 # Base ideal IoU target
                
                # Compute LRTB relative to this grid cell location mapped back to search image
                px = x * self.output_stride + (self.output_stride / 2)
                py = y * self.output_stride + (self.output_stride / 2)
                
                # Left, Right, Top, Bottom
                l = max(px - (cx - w/2), 0)
                r_dist = max((cx + w/2) - px, 0)
                t = max(py - (cy - h/2), 0)
                b = max((cy + h/2) - py, 0)
                
                reg_map[:, y, x] = torch.tensor([l, r_dist, t, b], dtype=torch.float32)
                
        return cls_map, reg_map, iou_map

    def __len__(self):
        raise NotImplementedError

    def __getitem__(self, idx):
        raise NotImplementedError


class MockUAVDataset(BaseTrackingDataset):
    """
    Provides mock sequences for integration testing and standalone training verification
    while real parsing logic for the physical datasets is finalized.
    """
    def __init__(self, num_samples=1000):
        super().__init__(data_dir=None)
        self.num_samples = num_samples

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # Generate random 12-channel tensors simulating RGB(3) + D(3) + T(3) + E(3)
        # We simply return normalized random floats.
        template = torch.randn(12, 64, 64, dtype=torch.float32)
        search = torch.randn(12, 128, 128, dtype=torch.float32)
        
        # Random GT box inside the 128x128 search region
        # [cx, cy, w, h]
        cx = np.random.uniform(32, 96)
        cy = np.random.uniform(32, 96)
        w = np.random.uniform(10, 40)
        h = np.random.uniform(10, 40)
        
        gt_cls, gt_reg, gt_iou = self.generate_target_maps([cx, cy, w, h])
        
        # Returns inputs ready for training + ground truths
        return {
            "search_s2d": search,
            "template_s2d": template,
            "gt_cls": gt_cls,
            "gt_reg": gt_reg,
            "gt_iou": torch.tensor([1.0], dtype=torch.float32),
            # We return a dummy mask for distill computations 
            # Note: 15x15 to match the feature size for feature-level masking
            "gt_mask": gt_cls.clone() 
        }
