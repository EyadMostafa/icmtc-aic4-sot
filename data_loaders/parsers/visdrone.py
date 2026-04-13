import random
import numpy as np
from pathlib import Path

class VisDroneParser:
    """
    Hardened VisDrone Parser.
    Adaptive to 4-column (x,y,w,h) or 8-column formats.
    """
    def __init__(self, root_dir, subset='train', max_occlusion=1):
        # 1. Resolve the parent directory
        base_path = Path(root_dir).resolve()
        self.subset = subset.lower()
        self.max_occlusion = max_occlusion
        
        # 2. Map the subset to the specific VisDrone folder naming convention
        folder_name = f"VisDrone2019-SOT-{self.subset}"
        self.root_dir = base_path / folder_name
        
        if not self.root_dir.exists():
            raise FileNotFoundError(f"VisDrone subset folder not found at {self.root_dir}. "
                                    f"Ensure your root_dir contains '{folder_name}'.")

        self.seq_dir = self.root_dir / 'sequences'
        self.ann_dir = self.root_dir / 'annotations'
        
        self.cache = {}
        self.valid_seq_keys = []
        failed_count = 0
        
        print(f"Scanning VisDrone ({self.subset}) into RAM...")
        
        ann_files = list(self.ann_dir.glob('*.txt'))
        
        for ann_path in ann_files:
            seq_name = ann_path.stem
            seq_path = self.seq_dir / seq_name
            
            if not seq_path.exists():
                failed_count += 1
                continue
                
            try:
                bboxes = []
                occlusions = []
                
                with open(ann_path, 'r', encoding='utf-8', errors='ignore') as f:
                    for line in f:
                        clean_line = line.strip().replace(',', ' ')
                        vals = clean_line.split()
                        
                        # ADAPTIVE COLUMN CHECK
                        if len(vals) >= 4:
                            bboxes.append([float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3])])
                            # If occlusion flag exists (index 7), use it; else default to 0
                            occ = int(vals[7]) if len(vals) >= 8 else 0
                            occlusions.append(occ)
                            
                if not bboxes:
                    continue

                bboxes = np.array(bboxes, dtype=np.float32)
                occlusions = np.array(occlusions, dtype=int)
                
                valid_indices = np.where(occlusions <= self.max_occlusion)[0].tolist()
                
                if len(valid_indices) >= 2:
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
            raise ValueError(f"FATAL: VisDrone {self.subset} initialization failed. "
                             f"Found {len(ann_files)} files but 0 valid sequences.")
            
        print(f"✅ VisDrone ({self.subset}) Cache complete: {len(self.valid_seq_keys)} sequences secured.")

    def sample_pair(self, min_frame_gap=5, max_frame_gap=100, min_area=100):
        max_retries = 100
        for _ in range(max_retries):
            seq_key = random.choice(self.valid_seq_keys)
            sd = self.cache[seq_key]
            z_idx = random.choice(sd['valid_indices'])
            
            valid_x = [i for i in sd['valid_indices'] 
                       if (z_idx - max_frame_gap <= i <= z_idx - min_frame_gap) or 
                          (z_idx + min_frame_gap <= i <= z_idx + max_frame_gap)]
            
            if not valid_x:
                valid_x = [i for i in sd['valid_indices'] if i != z_idx]
            
            if not valid_x: continue
                
            x_idx = random.choice(valid_x)
            bz, bx = sd['bboxes'][z_idx], sd['bboxes'][x_idx]
            
            if bz[2] * bz[3] < min_area or bx[2] * bx[3] < min_area:
                continue
            
            # Formatting for 'img0000001.jpg' convention
            iz = str(sd['path'] / f"img{(z_idx + 1):07d}.jpg")
            ix = str(sd['path'] / f"img{(x_idx + 1):07d}.jpg")

            return iz, bz, ix, bx
            
        raise RuntimeError(f"Failed to sample VisDrone ({self.subset}) pair.")