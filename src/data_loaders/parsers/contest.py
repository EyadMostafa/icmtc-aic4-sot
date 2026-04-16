import random
import numpy as np
from pathlib import Path

class ContestParser:
    """
    Parser for the AIC4 Competition Dataset.
    """
    def __init__(self, root_dir, subset='train'):
        self.root_dir = Path(root_dir)
        self.subset = subset.lower()
        
        search_dir = self.root_dir / self.subset
        
        self.cache = {}
        self.valid_seq_keys = []
        failed_count = 0
        
        seq_dirs = sorted([d for d in search_dir.iterdir() if d.is_dir()])
        
        print(f"Scanning and caching {len(seq_dirs)} Kaggle ({self.subset}) sequences into RAM...")
        
        for seq_path in seq_dirs:
            gt_path = seq_path / 'groundtruth.txt'
            img_dir = seq_path / 'img'
            
            try:
                bboxes = []
                with open(gt_path, 'r') as f:
                    for line in f:
                        vals = line.replace(',', ' ').split()
                        if len(vals) >= 4:
                            bboxes.append([float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3])])
                bboxes = np.array(bboxes, dtype=np.float32)
                
                img_count = len(list(img_dir.glob('*.jpg')))
                
                min_len = min(img_count, len(bboxes))
                bboxes = bboxes[:min_len]
                
                valid_indices = [
                    i for i in range(min_len) 
                    if bboxes[i][2] > 0 and bboxes[i][3] > 0
                ]
                
                if len(valid_indices) >= 2:
                    seq_name = seq_path.name
                    self.cache[seq_name] = {
                        'path': seq_path,
                        'valid_indices': valid_indices,
                        'bboxes': bboxes
                    }
                    self.valid_seq_keys.append(seq_name)
                    
            except Exception as e:
                if failed_count == 0:
                    print(f"First parsing exception caught on {seq_path.name}: {e}")
                failed_count += 1
                continue
                
        if failed_count > 0:
            print(f"WARNING: {failed_count} sequences dropped due to extreme corruption/missing files.")
            
        print(f"Kaggle SOT ({self.subset}) Cache complete: {len(self.valid_seq_keys)} valid sequences secured.")

    def get_img_path(self, seq_key, frame_idx):
        """
        Sequential image access for the AIC4 Competition Dataset.
        Structure: seq_path / 'img' / 00000001.jpg
        """
        if seq_key not in self.cache:
            return None
            
        seq_data = self.cache[seq_key]
        seq_path = seq_data['path']
        
        img_name = f"{(frame_idx + 1):08d}.jpg"
        img_path = seq_path / 'img' / img_name
        
        return str(img_path) if img_path.exists() else None

    def sample_pair(self, min_frame_gap=10, max_frame_gap=100):
        max_retries = 100

        for _ in range(max_retries):
            seq_key = random.choice(self.valid_seq_keys)
            seq_data = self.cache[seq_key]
            
            valid_indices = seq_data['valid_indices']
            bboxes = seq_data['bboxes']
            seq_path = seq_data['path']
            
            z_idx = random.choice(valid_indices)
            
            valid_x_indices = [
                i for i in valid_indices 
                if (z_idx - max_frame_gap <= i <= z_idx - min_frame_gap) or 
                   (z_idx + min_frame_gap <= i <= z_idx + max_frame_gap)
            ]
            
            if not valid_x_indices:
                min_x = max(0, z_idx - max_frame_gap)
                max_x = z_idx + max_frame_gap
                valid_x_indices = [i for i in valid_indices if min_x <= i <= max_x and i != z_idx]
            
            if not valid_x_indices:
                continue
                
            x_idx = random.choice(valid_x_indices)
            
            bbox_z = bboxes[z_idx]
            bbox_x = bboxes[x_idx]
            
            if bbox_z[2] <= 0 or bbox_z[3] <= 0 or bbox_x[2] <= 0 or bbox_x[3] <= 0:
                continue
            
            img_z_path = str(seq_path / "img" / f"{(z_idx + 1):08d}.jpg")
            img_x_path = str(seq_path / "img" / f"{(x_idx + 1):08d}.jpg")
            
            return img_z_path, bbox_z, img_x_path, bbox_x
        
        raise RuntimeError(f"Failed to sample a valid pair after {max_retries} attempts.")