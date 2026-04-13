import random
import numpy as np
from pathlib import Path

class LaSOTParser:
    """
    Parser for LaSOT (Large-scale Single Object Tracking).
    Targets official hierarchical structure (e.g., LaSOT/drone/drone-1/).
    Includes defensive parsing for single-line array anomalies.
    """
    def __init__(self, root_dir, target_categories=['airplane', 'drone']):
        self.root_dir = Path(root_dir)
        self.target_categories = [cat.lower() for cat in target_categories]
        
        self.cache = {}
        self.valid_seq_keys = []
        failed_count = 0
        
        print(f"Scanning LaSOT official structure for categories {self.target_categories} into RAM...")
        
        # 1. Locate the specific category directories
        category_dirs = [
            d for d in self.root_dir.iterdir() 
            if d.is_dir() and d.name.lower() in self.target_categories
        ]
        
        for cat_dir in category_dirs:
            # 2. Iterate through sequences inside the category folder
            seq_dirs = [d for d in cat_dir.iterdir() if d.is_dir()]
            
            for seq_path in seq_dirs:
                gt_path = seq_path / 'groundtruth.txt'
                full_occ_path = seq_path / 'full_occlusion.txt'
                out_of_view_path = seq_path / 'out_of_view.txt'
                
                try:
                    # Defensive Bounding Box Parsing
                    bboxes = []
                    with open(gt_path, 'r') as f:
                        for line in f:
                            vals = line.replace(',', ' ').split()
                            if len(vals) >= 4:
                                bboxes.append([float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3])])
                    bboxes = np.array(bboxes, dtype=np.float32)
                    
                    # Defensive Boolean Array Parsing (Solves the drone-7 single-line bug)
                    with open(full_occ_path, 'r') as f:
                        full_occ = np.array(f.read().replace(',', ' ').split(), dtype=int)
                        
                    with open(out_of_view_path, 'r') as f:
                        out_of_view = np.array(f.read().replace(',', ' ').split(), dtype=int)
                    
                    # Align lengths (just in case a file is missing a trailing frame)
                    min_len = min(len(full_occ), len(out_of_view), len(bboxes))
                    full_occ = full_occ[:min_len]
                    out_of_view = out_of_view[:min_len]
                    bboxes = bboxes[:min_len]
                    
                    # Valid indices: Not fully occluded and not out of view
                    valid_indices = np.where((full_occ == 0) & (out_of_view == 0))[0].tolist()
                    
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
                        print(f"⚠️ First parsing exception caught on {seq_path.name}: {e}")
                    failed_count += 1
                    continue
                    
        if failed_count > 0:
            print(f"⚠️ WARNING: {failed_count} sequences were dropped due to extreme parsing errors.")
            
        if not self.valid_seq_keys:
            raise ValueError(f"FATAL: LaSOT initialized with 0 valid sequences! Check your directory structure.")
            
        print(f"✅ LaSOT Cache complete: {len(self.valid_seq_keys)} aerial sequences secured.")

    def sample_pair(self, min_frame_gap=10, max_frame_gap=500, min_area=100):
        max_retries = 100

        for _ in range(max_retries):
            seq_key = random.choice(self.valid_seq_keys)
            seq_data = self.cache[seq_key]
            
            valid_indices = seq_data['valid_indices']
            bboxes = seq_data['bboxes']
            seq_path = seq_data['path']
            
            z_idx = random.choice(valid_indices)
            
            # The Exclusion Zone
            valid_x_indices = [
                i for i in valid_indices 
                if (z_idx - max_frame_gap <= i <= z_idx - min_frame_gap) or 
                   (z_idx + min_frame_gap <= i <= z_idx + max_frame_gap)
            ]
            
            # The Fallback
            if not valid_x_indices:
                min_x = max(0, z_idx - max_frame_gap)
                max_x = z_idx + max_frame_gap
                valid_x_indices = [i for i in valid_indices if min_x <= i <= max_x and i != z_idx]
            
            if not valid_x_indices:
                continue
                
            x_idx = random.choice(valid_x_indices)
            
            bbox_z = bboxes[z_idx]
            bbox_x = bboxes[x_idx]
            
            # Mathematical Sanity and Area Checks
            if bbox_z[2] <= 0 or bbox_z[3] <= 0 or bbox_x[2] <= 0 or bbox_x[3] <= 0:
                continue
            if (bbox_z[2] * bbox_z[3] < min_area) or (bbox_x[2] * bbox_x[3] < min_area):
                continue
            
            # LaSOT stores images inside an 'img' subdirectory
            img_z_path = str(seq_path / 'img' / f"{(z_idx + 1):08d}.jpg")
            img_x_path = str(seq_path / 'img' / f"{(x_idx + 1):08d}.jpg")
            
            return img_z_path, bbox_z, img_x_path, bbox_x
            
        raise RuntimeError(f"Failed to sample a valid pair after {max_retries} attempts.")