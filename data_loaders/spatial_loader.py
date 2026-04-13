import cv2
import torch
import random
import numpy as np
import albumentations as A
from torch.utils.data import Dataset

class SpatialLoader(Dataset):
    """
    Dataloader 1: The Spatial Engine.
    Engineered for high-throughput Siamese training with 
    aerodynamic jitter and photometric robustness.
    """
    def __init__(self, parsers_dict, probabilities=None, template_size=127, search_size=255, epoch_length=100_000):
        self.parsers = parsers_dict
        self.parser_keys = list(self.parsers.keys())
        
        # Default to equal distribution if no weights provided
        self.probabilities = probabilities if probabilities else [1.0/len(self.parser_keys)]*len(self.parser_keys)
        
        self.template_size = template_size
        self.search_size = search_size
        self.epoch_length = epoch_length

        # Template (Z) represents clean memory
        self.template_transform = A.Compose([
            A.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, p=0.2),
        ], bbox_params=A.BboxParams(format='coco', label_fields=[]))

        # Search (X) represents chaotic aerial feed
        self.search_transform = A.Compose([
            A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, p=0.5),
            # Simulates UAV vibration and rapid motion
            A.MotionBlur(blur_limit=7, p=0.3), 
            # Random Erasing: Forces network to learn partial features
            A.CoarseDropout(max_holes=1, max_height=30, max_width=30, p=0.2),
            # Simulates drone roll
            A.SafeRotate(limit=15, p=0.2)
        ], bbox_params=A.BboxParams(format='coco', label_fields=[]))

    def __len__(self):
        return self.epoch_length

    def _get_siamese_crop(self, img, cx, cy, original_crop_size, target_tensor_size):
        """
        Crops a square region with background-mean padding for edge-cases.
        """
        x1, y1 = int(round(cx - original_crop_size / 2)), int(round(cy - original_crop_size / 2))
        x2, y2 = int(round(cx + original_crop_size / 2)), int(round(cy + original_crop_size / 2))

        img_h, img_w = img.shape[:2]
        pad_left, pad_top = max(0, -x1), max(0, -y1)
        pad_right, pad_bottom = max(0, x2 - img_w), max(0, y2 - img_h)

        crop = img[max(0, y1):min(img_h, y2), max(0, x1):min(img_w, x2)]

        if pad_left > 0 or pad_top > 0 or pad_right > 0 or pad_bottom > 0:
            crop = cv2.copyMakeBorder(crop, pad_top, pad_bottom, pad_left, pad_right,
                                      cv2.BORDER_CONSTANT, value=cv2.mean(img)[:3])

        return cv2.resize(crop, (target_tensor_size, target_tensor_size))

    def __getitem__(self, idx):
        # 1. Roulette: Choose Dataset
        d_name = random.choices(self.parser_keys, weights=self.probabilities)[0]
        parser = self.parsers[d_name]

        # 2. Sample Siamese Pair from Parser Cache
        z_path, z_bbox, x_path, x_bbox = parser.sample_pair()

        # 3. CPU Load & Decode
        img_z = cv2.cvtColor(cv2.imread(z_path), cv2.COLOR_BGR2RGB)
        img_x = cv2.cvtColor(cv2.imread(x_path), cv2.COLOR_BGR2RGB)

        w_z, h_z = z_bbox[2], z_bbox[3]
        # p_z: context amount
        p_z = (w_z + h_z) / 2
        # s_z: total size of the template crop
        s_z = np.sqrt((w_z + p_z) * (h_z + p_z))
        
        # Base Search area size
        s_x_base = s_z * (self.search_size / self.template_size)
        
        # SCALE JITTER: Randomize Z-axis depth by +/- 30%
        scale_jitter = random.uniform(0.7, 1.3)
        s_x = s_x_base * scale_jitter

        # 4. TEMPLATE (Z) - Centered extraction
        cx_z, cy_z = z_bbox[0] + w_z/2, z_bbox[1] + h_z/2
        crop_z = self._get_siamese_crop(img_z, cx_z, cy_z, s_z, self.template_size)
        
        z_scale = self.template_size / s_z
        local_bbox_z = np.array([
            self.template_size/2 - (w_z*z_scale)/2, 
            self.template_size/2 - (h_z*z_scale)/2, 
            w_z*z_scale, h_z*z_scale
        ], dtype=np.float32)

        # 5. SEARCH (X) - TRANSLATION JITTER (Anti-Center Bias)
        # Shift the crop center by up to 25% of the target size
        max_shift = (s_z / 2) * 0.25 
        sx, sy = random.uniform(-max_shift, max_shift), random.uniform(-max_shift, max_shift)
        
        crop_center_x = (x_bbox[0] + x_bbox[2]/2) + sx
        crop_center_y = (x_bbox[1] + x_bbox[3]/2) + sy
        
        crop_x = self._get_siamese_crop(img_x, crop_center_x, crop_center_y, s_x, self.search_size)
        
        x_scale = self.search_size / s_x
        # Map target back to local coordinates relative to the shifted crop center
        lx, ly = (self.search_size/2) - (sx * x_scale), (self.search_size/2) - (sy * x_scale)
        local_bbox_x = np.array([
            lx - (x_bbox[2]*x_scale)/2, 
            ly - (x_bbox[3]*x_scale)/2, 
            x_bbox[2]*x_scale, x_bbox[3]*x_scale
        ], dtype=np.float32)


        # 6. Strict Clamping: Prevent Albumentations ValueError and Geometric Drift
        for box, sz in [(local_bbox_z, self.template_size), (local_bbox_x, self.search_size)]:
            x1_orig, y1_orig, w_orig, h_orig = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            
            # Calculate absolute opposite corners and clamp them all
            x1 = max(0.0, x1_orig)
            y1 = max(0.0, y1_orig)
            x2 = min(float(sz), x1_orig + w_orig)
            y2 = min(float(sz), y1_orig + h_orig)
            
            # Reassign [x, y, w, h]
            box[0], box[1] = x1, y1
            box[2], box[3] = max(0.0, x2 - x1), max(0.0, y2 - y1)

        # 7. Apply Asymmetric Photometric Augmentations
        z_trans = self.template_transform(image=crop_z, bboxes=[local_bbox_z.tolist()])
        crop_z = z_trans['image']
        if z_trans['bboxes']:
            local_bbox_z = np.array(z_trans['bboxes'][0], dtype=np.float32)

        x_trans = self.search_transform(image=crop_x, bboxes=[local_bbox_x.tolist()])
        crop_x = x_trans['image']
        if x_trans['bboxes']:
            local_bbox_x = np.array(x_trans['bboxes'][0], dtype=np.float32)

        # 8. Tensorization for A100 DMA
        return {
            'template': torch.from_numpy(crop_z).permute(2,0,1).float() / 255.0,
            'search': torch.from_numpy(crop_x).permute(2,0,1).float() / 255.0,
            'template_bbox': torch.tensor(local_bbox_z),
            'search_bbox': torch.tensor(local_bbox_x),
            'dataset_source': d_name
        }