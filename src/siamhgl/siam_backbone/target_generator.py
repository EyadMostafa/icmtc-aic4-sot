import torch

class SiamCARTargetGenerator:
    """
    SiamCAR Target Engine - Strict Equation 5 Compliance.
    Maps GT boxes to (l, t, r, b) and calculates Center-ness without 
    redundant box-shrinking constraints.
    """
    def __init__(self, grid_size=25, stride=8):
        self.grid_size = grid_size
        self.stride = stride
        
        # cx = floor(s/2) + i * s
        offset = stride // 2 
        shift = torch.arange(0, grid_size) * stride + offset
        
        # Grid coordinates [25, 25]
        self.grid_y, self.grid_x = torch.meshgrid(shift, shift, indexing='ij')

    def to(self, device):
        self.grid_x = self.grid_x.to(device)
        self.grid_y = self.grid_y.to(device)
        return self

    @torch.no_grad()
    def __call__(self, gt_bboxes):
        """
        Calculates targets based purely on l,t,r,b > 0.
        Expects gt_bboxes as [Batch, 4] in [x, y, w, h] format.
        """
        B = gt_bboxes.shape[0]
        
        x1, y1, w, h = gt_bboxes.chunk(4, dim=1) 
        x2 = x1 + w
        y2 = y1 + h
        
        # Expand grids for broadcasting
        grid_x = self.grid_x.unsqueeze(0)
        grid_y = self.grid_y.unsqueeze(0)
        
        # 1. Regression Calculation (l, t, r, b)
        l = grid_x - x1.view(B, 1, 1)
        t = grid_y - y1.view(B, 1, 1)
        r = x2.view(B, 1, 1) - grid_x
        b = y2.view(B, 1, 1) - grid_y

        # 2. Indicator Function I(t)
        # The pixel is foreground if and only if it is inside the box.
        is_in_bbox = (l > 0) & (r > 0) & (t > 0) & (b > 0)
        labels = is_in_bbox.long() 
        
        # 3. Center-ness Calculation
        dist_min_h = torch.min(l, r)
        dist_max_h = torch.max(l, r)
        dist_min_v = torch.min(t, b)
        dist_max_v = torch.max(t, b)
        
        centerness = torch.sqrt(
            (dist_min_h / dist_max_h.clamp(min=1e-6)) * (dist_min_v / dist_max_v.clamp(min=1e-6))
        )
        
        reg_targets = torch.stack([l, t, r, b], dim=1) # [B, 4, 25, 25]
        cen_targets = (centerness * labels.float()).unsqueeze(1) # [B, 1, 25, 25]
        
        return labels, reg_targets, cen_targets