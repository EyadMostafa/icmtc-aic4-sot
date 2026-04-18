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
        """FRAME N: Track the object (Phase 1 Geometry Matched)"""
        
        context_amount = 0.5
        wc_z = self.size[0] + context_amount * np.sum(self.size)
        hc_z = self.size[1] + context_amount * np.sum(self.size)
        s_z = np.sqrt(wc_z * hc_z)
        
        s_x = s_z * (255.0 / 127.0)
        
        x_crop = self._get_subwindow(image, self.center_pos, 255, s_x)
        
        # DEFENSE 2: Dynamic Nighttime Gamma Correction (Fixed for [0, 1] space)
        if x_crop.mean().item() < 0.15: 
            x_crop = torch.pow(x_crop, 0.5) 
        
        with torch.no_grad():
            x_features = self.model.backbone(x_crop)
            correlated_features = self.model.neck(self.template_features, x_features)
            cls, cen, reg = self.model.head(correlated_features)
            
            cls = F.softmax(cls, dim=1)
            cls = cls[:, 1, :, :]  # Slice Channel 1
            cls = cls.squeeze().cpu().numpy().flatten()
            
            cen = torch.sigmoid(cen).squeeze().cpu().numpy().flatten()
            reg = reg.squeeze().reshape(4, -1).cpu().numpy()
        
        # Convert prev_size from Image Pixels to 255x255 Crop Pixels for the penalty
        scale_to_crop = 255.0 / s_x
        prev_size_in_crop = self.size * scale_to_crop
        
        l, t, r, b, q_idx = self.inference.track_frame(cls, cen, reg, prev_size_in_crop)
        
        q_y, q_x = np.unravel_index(q_idx, (self.feat_size, self.feat_size))
        
        # 2. FIX THE GEOMETRIC PHASE SHIFT
        # Perfectly invert the target_generator.py physical mapping
        grid_x_crop = q_x * self.stride + (self.stride // 2)
        grid_y_crop = q_y * self.stride + (self.stride // 2)
        
        # Calculate the predicted center of the object in 255x255 crop coordinates
        cx_crop = grid_x_crop + (r - l) * 0.5
        cy_crop = grid_y_crop + (b - t) * 0.5
        
        # Calculate the shift relative to the physical center of the 255x255 crop (127.5)
        res_x = cx_crop - 127.5
        res_y = cy_crop - 127.5

        # if not hasattr(self, 'debug_printed'):
        #     print("\n" + "="*30)
        #     print("=== FRAME 1 TELEMETRY === ")
        #     print(f"1. Max Cls Score:  {cls.max():.4f} | Mean Cls: {cls.mean():.4f}")
        #     print(f"2. Max Cen Score:  {cen.max():.4f} | Mean Cen: {cen.mean():.4f}")
        #     print(f"3. Grid Chosen:    (x: {q_x}, y: {q_y})")
        #     print(f"4. Raw Box (l,t,r,b): {l:.2f}, {t:.2f}, {r:.2f}, {b:.2f}")
        #     print(f"5. Shift (res_x, y):  {res_x:.2f}, {res_y:.2f}")
        #     print(f"6. Crop Scale (s_x):  {s_x:.2f}")
        #     print("==========================" + "\n")
        #     self.debug_printed = True
        
        # Map the shift back to original Image Pixels
        scale = s_x / 255.0
        
        # Smooth the size to prevent jitter
        lr = 0.35 

        prev_center = self.center_pos.copy()
        prev_size = self.size.copy()

        new_center = prev_center + np.array([res_x, res_y]) * scale
        new_size = np.array([l + r, t + b]) * scale

        self.center_pos = new_center * lr + prev_center * (1 - lr)
        self.size = new_size * lr + prev_size * (1 - lr)

        # The Anti-Explosion Clamps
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