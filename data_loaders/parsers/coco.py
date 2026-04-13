import random
import numpy as np
from pathlib import Path
from pycocotools.coco import COCO

class COCOParser:
    """
    Parser for COCO (Static Image Pseudo-Pairs).
    Supports both 'train' and 'val' subsets using standard COCO 2017 structure.
    Uses pycocotools for C-level RAM caching.
    """
    def __init__(self, root_dir, subset='train', min_area=200):
        self.root_dir = Path(root_dir)
        self.subset = subset.lower() # 'train' or 'val'
        self.min_area = min_area
        
        self.img_dir = self.root_dir / f'{self.subset}2017'
        self.ann_file = self.root_dir / 'annotations' / f'instances_{self.subset}2017.json'
        
        print(f"Loading COCO ({self.subset}) annotations into RAM...")
        try:
            self.coco = COCO(str(self.ann_file))
        except Exception as e:
            raise FileNotFoundError(f"Failed to load COCO annotations at {self.ann_file}. Ensure your COCO directory has an 'annotations' folder. Error: {e}")
            
        self.valid_ann_ids = []
        
        print(f"Filtering valid bounding boxes for COCO {self.subset}...")
        all_ann_ids = self.coco.getAnnIds()
        all_anns = self.coco.loadAnns(all_ann_ids)
        
        for ann in all_anns:
            # Reject Crowd images
            if ann.get('iscrowd', 0) == 1:
                continue
                
            bbox = ann['bbox'] # [x_min, y_min, width, height]
            
            bbox_area = bbox[2] * bbox[3]
            if bbox[2] > 0 and bbox[3] > 0 and bbox_area >= self.min_area:
                self.valid_ann_ids.append(ann['id'])
                
        if not self.valid_ann_ids:
            raise ValueError(f"COCO ({self.subset}) initialization failed: 0 valid annotations found. Check your min_area threshold.")
        
        print(f"COCO ({self.subset}) Parser ready: {len(self.valid_ann_ids)} clean targets secured.")


    def sample_pair(self):
        """
        Returns the IDENTICAL image path and bbox for both Z and X.
        """
        max_retries = 100

        for _ in range(max_retries):
            ann_id = random.choice(self.valid_ann_ids)
            
            ann = self.coco.loadAnns([ann_id])[0]
            bbox = np.array(ann['bbox'], dtype=np.float32)
            
            if bbox[2] <= 0 or bbox[3] <= 0:
                continue
                
            img_id = ann['image_id']
            img_info = self.coco.loadImgs([img_id])[0]
            img_path = str(self.img_dir / img_info['file_name'])
            
            return img_path, bbox, img_path, bbox
            
        raise RuntimeError(f"Failed to sample a valid pseudo-pair after {max_retries} attempts.")