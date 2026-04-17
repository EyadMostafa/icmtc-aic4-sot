import torch
import cv2
import numpy as np

import torch.nn.functional as F

class SiamCARTracker:
    def __init__(self, model, inference_engine, device='cuda', feat_size=26, stride=8):
        self.model = model.to(device).eval()
        self.inference = inference_engine
        self.device = device
        
        self.feat_size = feat_size
        self.stride = stride
        
        self.center_pos = None
        self.size = None
        self.template_features = None

    def _get_subwindow(self, image, center, model_sz, original_sz):
        """Crops and normalizes the search/template region."""
        crop = cv2.getRectSubPix(image, (int(original_sz), int(original_sz)), center)
        crop = cv2.resize(crop, (model_sz, model_sz))
        
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        
        crop = crop.transpose(2, 0, 1) # HWC -> CHW
        crop = torch.from_numpy(crop).unsqueeze(0).to(self.device)
        
        # SpatialLoader Normalization: Strictly [0.0, 1.0]
        return crop.float() / 255.0

    def init(self, image, bbox):
        """FRAME 0: Initialize the template (z)"""
        x, y, w, h = bbox
        self.center_pos = np.array([x + w/2, y + h/2])
        self.size = np.array([w, h])
        
        context_amount = 0.5
        wc_z = w + context_amount * (w + h)
        hc_z = h + context_amount * (w + h)
        s_z = np.sqrt(wc_z * hc_z)
        
        z_crop = self._get_subwindow(image, self.center_pos, 127, s_z)
        
        with torch.no_grad():
            self.template_features = self.model.backbone(z_crop)

    def track(self, image):
        """FRAME N: Track the object with Competition Defenses"""
        
        # DEFENSE 1: Dynamic Search Area Scaling (Anti-UAV)
        target_area = self.size[0] * self.size[1]
        image_area = image.shape[0] * image.shape[1]
        
        # If target is microscopic (<0.5% of frame), zoom out to catch fast motion
        context_factor = 3.5 if (target_area / image_area) < 0.005 else 2.0
        
        # Calculate search size using the dynamic context factor
        wc_x = self.size[0] + context_factor * np.sum(self.size)
        hc_x = self.size[1] + context_factor * np.sum(self.size)
        s_x = np.sqrt(wc_x * hc_x)
        
        x_crop = self._get_subwindow(image, self.center_pos, 255, s_x)
        
        # DEFENSE 2: Dynamic Nighttime Gamma Correction
        if x_crop.mean().item() < -0.2: # Rough threshold for normalized dark image
            x_crop = torch.sign(x_crop) * torch.pow(torch.abs(x_crop), 0.5) 
        
        with torch.no_grad():
            x_features = self.model.backbone(x_crop)
            
            correlated_features = self.model.neck(self.template_features, x_features)
            
            cls, cen, reg = self.model.head(correlated_features)
            
            cls = F.softmax(cls, dim=1)
            cls = cls[:, 1, :, :]  # Slice Channel 1
            cls = cls.squeeze().cpu().numpy().flatten()
            
            cen = torch.sigmoid(cen).squeeze().cpu().numpy().flatten()
            reg = reg.squeeze().reshape(4, -1).cpu().numpy()

        l, t, r, b, q_idx = self.inference.track_frame(cls, cen, reg, self.size)
        
        # 1. Find the 2D coordinates of the winning grid point
        q_y, q_x = np.unravel_index(q_idx, (self.feat_size, self.feat_size))
        
        # 2. Calculate distance from the center of the grid (12.5) multiplied by stride (8)
        grid_center = (self.feat_size - 1) / 2.0
        offset_x = (q_x - grid_center) * self.stride
        offset_y = (q_y - grid_center) * self.stride
        
        # 3. Add the grid offset to the box center calculations
        res_x = offset_x + (r - l) * 0.5
        res_y = offset_y + (b - t) * 0.5
        
        scale = s_x / 255.0
        
        # Smooth the size to prevent jitter (standard tracking practice)
        lr = 0.35 

        prev_center = self.center_pos.copy()
        prev_size = self.size.copy()

        new_center = prev_center + np.array([res_x, res_y]) * scale
        new_size = np.array([l + r, t + b]) * scale

        self.center_pos = new_center * lr + prev_center * (1 - lr)
        self.size = new_size * lr + prev_size * (1 - lr)

        # safe measures
        image_h, image_w = image.shape[:2]
        max_size = np.array([image_w, image_h]) * 1.5
        min_size = np.array([10.0, 10.0])
        self.size = np.clip(self.size, a_min=min_size, a_max=max_size)

        self.center_pos[0] = np.clip(self.center_pos[0], 0, image_w)
        self.center_pos[1] = np.clip(self.center_pos[1], 0, image_h)
        
        return [
            self.center_pos[0] - self.size[0]/2, 
            self.center_pos[1] - self.size[1]/2, 
            self.size[0], 
            self.size[1]
        ]