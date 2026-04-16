import random
import numpy as np
from pathlib import Path

class VisDroneParser:
    def __init__(self, root_dir, subset='train', max_occlusion=1):
        base_path = Path(root_dir).resolve()
        self.subset = subset.lower()
        self.max_occlusion = max_occlusion
        
        folder_name = f"VisDrone2019-SOT-{self.subset}"
        self.root_dir = base_path / folder_name
        
        if not self.root_dir.exists():
            self.root_dir = base_path 

        self.seq_dir = self.root_dir / 'sequences'
        self.ann_dir = self.root_dir / 'annotations'
        
        self.cache = {}
        self.valid_seq_keys = []
        
        print(f"Scanning VisDrone ({self.subset})...")
        ann_files = list(self.ann_dir.glob('*.txt'))
        
        for ann_path in ann_files:
            seq_name = ann_path.stem
            seq_path = self.seq_dir / seq_name
            
            if not seq_path.exists(): continue
                
            try:
                bboxes, occlusions = [], []
                with open(ann_path, 'r') as f:
                    for line in f:
                        vals = line.strip().replace(',', ' ').split()
                        if len(vals) >= 4:
                            bboxes.append([float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3])])
                            occ = int(vals[7]) if len(vals) >= 8 else 0
                            occlusions.append(occ)
                
                if not bboxes: continue

                self.cache[seq_name] = {
                    'path': seq_path,
                    'valid_indices': np.where(np.array(occlusions) <= self.max_occlusion)[0].tolist(),
                    'bboxes': np.array(bboxes, dtype=np.float32)
                }
                self.valid_seq_keys.append(seq_name)
            except: continue
            
        print(f"✅ Secured {len(self.valid_seq_keys)} sequences.")

    def get_img_path(self, seq_name, frame_idx):
        """
        SMART PATH DETECTION:
        Checks for /img/ subfolder and different naming conventions.
        """
        sd = self.cache[seq_name]
        seq_path = sd['path']
        f_num = frame_idx + 1
        
        candidates = [
            seq_path / f"{f_num:07d}.jpg",          # 0000001.jpg
            seq_path / "img" / f"{f_num:07d}.jpg",   # img/0000001.jpg
            seq_path / f"img{f_num:07d}.jpg",       # img0000001.jpg
            seq_path / "img" / f"{f_num:08d}.jpg",   # img/00000001.jpg
        ]
        
        for cand in candidates:
            if cand.exists():
                return str(cand)
        
        return None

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
            
            iz = self.get_img_path(seq_key, z_idx)
            ix = self.get_img_path(seq_key, x_idx)
            
            return iz, bz, ix, bx
            
        raise RuntimeError(f"Failed to sample VisDrone ({self.subset}) pair.")