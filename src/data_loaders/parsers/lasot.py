import random
import numpy as np
from pathlib import Path

class LaSOTParser:
    """
    Flattened LaSOT Parser.
    Targets a structure where all sequences (bird, drone, plane) 
    live directly inside: root_dir / subset / sequence_folder
    """
    def __init__(self, root_dir, subset='train'):
        self.root_dir = Path(root_dir) / subset
        
        self.cache = {}
        self.valid_seq_keys = []
        failed_count = 0
        
        if not self.root_dir.exists():
            raise FileNotFoundError(f"Directory not found: {self.root_dir}")

        print(f"Caching all sequences found in {self.root_dir}...")
        
        target_sequences = [d for d in self.root_dir.iterdir() if d.is_dir()]
        
        for seq_path in target_sequences:
            gt_path = seq_path / 'groundtruth.txt'
            full_occ_path = seq_path / 'full_occlusion.txt'
            out_of_view_path = seq_path / 'out_of_view.txt'
            
            # Skip if critical files are missing
            if not all(p.exists() for p in [gt_path, full_occ_path, out_of_view_path]):
                continue

            try:
                # Defensive Bounding Box Parsing
                bboxes = []
                with open(gt_path, 'r') as f:
                    for line in f:
                        vals = line.replace(',', ' ').split()
                        if len(vals) >= 4:
                            bboxes.append([float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3])])
                bboxes = np.array(bboxes, dtype=np.float32)
                
                # Defensive Boolean Array Parsing (handles single-line formats)
                with open(full_occ_path, 'r') as f:
                    full_occ = np.array(f.read().replace(',', ' ').split(), dtype=int)
                    
                with open(out_of_view_path, 'r') as f:
                    out_of_view = np.array(f.read().replace(',', ' ').split(), dtype=int)
                
                # Align lengths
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
                failed_count += 1
                continue
                    
        if not self.valid_seq_keys:
            raise ValueError(f"FATAL: 0 sequences found in {self.root_dir}!")
            
        print(f"{subset.upper()} Cache complete: {len(self.valid_seq_keys)} sequences indexed.")

    def get_img_path(self, seq_key, frame_idx):
        """
        Standardized image access for LaSOT evaluation.
        LaSOT structure: seq_path / 'img' / 00000001.jpg
        """
        if seq_key not in self.cache:
            return None
            
        seq_data = self.cache[seq_key]
        seq_path = seq_data['path']
        
        # LaSOT uses 8-digit padding inside an 'img' folder
        img_name = f"{(frame_idx + 1):08d}.jpg"
        img_path = seq_path / 'img' / img_name
        
        return str(img_path) if img_path.exists() else None

    def sample_pair(self, min_frame_gap=10, max_frame_gap=500, min_area=100):
        """
        Samples a Template (Z) and a Search (X) frame from a random sequence.
        """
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
            
            # Fallback if the gap is too restrictive
            if not valid_x_indices:
                min_x = max(0, z_idx - max_frame_gap)
                max_x = z_idx + max_frame_gap
                valid_x_indices = [i for i in valid_indices if min_x <= i <= max_x and i != z_idx]
            
            if not valid_x_indices:
                continue
                
            x_idx = random.choice(valid_x_indices)
            bbox_z, bbox_x = bboxes[z_idx], bboxes[x_idx]
            
            # Final sanity check on areas
            if bbox_z[2] <= 0 or bbox_z[3] <= 0 or bbox_x[2] <= 0 or bbox_x[3] <= 0:
                continue
            if (bbox_z[2] * bbox_z[3] < min_area) or (bbox_x[2] * bbox_x[3] < min_area):
                continue
            
            # Resolve image paths
            img_z_path = str(seq_path / 'img' / f"{(z_idx + 1):08d}.jpg")
            img_x_path = str(seq_path / 'img' / f"{(x_idx + 1):08d}.jpg")
            
            return img_z_path, bbox_z, img_x_path, bbox_x
            
        raise RuntimeError(f"Failed to sample a valid pair after {max_retries} attempts.")