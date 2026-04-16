import random
import numpy as np
from pathlib import Path

class GOT10kParser:
    """
    Parser for GOT-10k.
    Optimized with Defensive Line-by-Line Parsing and RAM Caching.
    Enforces minimum spatial gaps to prevent lazy learning.
    """
    def __init__(self, root_dir, subset='train', max_occlusion=7):
        self.root_dir = Path(root_dir)
        self.max_occlusion = max_occlusion
        self.subset = subset.lower()
        
        search_dir = self.root_dir / self.subset if (self.root_dir / self.subset).exists() else self.root_dir
        prefix = f"GOT-10k_{self.subset.capitalize()}"
        
        self.cache = {}
        self.valid_seq_keys = []
        failed_count = 0
        
        seq_dirs = sorted([
            d for d in search_dir.iterdir() 
            if d.is_dir() and d.name.startswith(prefix)
        ])
        
        print(f"Scanning and caching {len(seq_dirs)} GOT-10k ({self.subset}) sequences into RAM...")
        
        for seq_path in seq_dirs:
            absence_path = seq_path / 'absence.label'
            cover_path = seq_path / 'cover.label'
            gt_path = seq_path / 'groundtruth.txt'
            
            try:
                # Standard loading for 1D arrays
                absence = np.loadtxt(absence_path, dtype=int)
                cover = np.loadtxt(cover_path, dtype=int)
                
                # DEFENSIVE PARSING for Bounding Boxes
                # Replaces commas and tabs with spaces to handle ALL formatting quirks
                bboxes = []
                with open(gt_path, 'r') as f:
                    for line in f:
                        vals = line.replace(',', ' ').split()
                        if len(vals) >= 4:
                            bboxes.append([float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3])])
                bboxes = np.array(bboxes, dtype=np.float32)
                
                # Verify length alignment (in case a label file is missing a line)
                min_len = min(len(absence), len(cover), len(bboxes))
                absence = absence[:min_len]
                cover = cover[:min_len]
                bboxes = bboxes[:min_len]
                
                valid_indices = np.where((absence == 0) & (cover <= self.max_occlusion))[0].tolist()
                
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
            print(f"WARNING: {failed_count} sequences dropped due to extreme corruption/missing files.")
            
        print(f"✅ GOT-10k ({self.subset}) Cache complete: {len(self.valid_seq_keys)} valid sequences secured.")

    def get_img_path(self, seq_key, frame_idx):
        """
        Provides sequential image access for the Evaluation Loop.
        """
        if seq_key not in self.cache:
            return None
            
        seq_path = self.cache[seq_key]['path']
        img_name = f"{(frame_idx + 1):08d}.jpg"
        img_path = seq_path / img_name
        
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
            
            # Mathematical Sanity Check
            if bbox_z[2] <= 0 or bbox_z[3] <= 0 or bbox_x[2] <= 0 or bbox_x[3] <= 0:
                continue
            
            img_z_path = str(seq_path / f"{(z_idx + 1):08d}.jpg")
            img_x_path = str(seq_path / f"{(x_idx + 1):08d}.jpg")
            
            return img_z_path, bbox_z, img_x_path, bbox_x
        
        raise RuntimeError(f"Failed to sample a valid pair after {max_retries} attempts.")