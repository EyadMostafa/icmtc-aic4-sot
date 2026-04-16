import numpy as np

class SiamCARInference:
    def __init__(self, lambda_d=0.44, k=3, feat_size=26, penalty_k=0.04):
        """
        Initializes the inference engine with standard SiamCAR hyperparameters.
        """
        self.lambda_d = lambda_d
        self.k = k
        self.feat_size = feat_size
        self.penalty_k = penalty_k
        
        # Pre-compute the 2D Hanning window (H)
        hanning = np.hanning(self.feat_size)
        self.window = np.outer(hanning, hanning).flatten()

    def calculate_scale_penalty(self, pred_w, pred_h, prev_w, prev_h):
        """
        Calculates p_ij based on the change in size and aspect ratio 
        between the previous frame and the current predictions.
        """
        pad = (pred_w + pred_h) * 0.5
        sz = np.sqrt((pred_w + pad) * (pred_h + pad))
        prev_sz = np.sqrt((prev_w + pad) * (prev_h + pad))
        
        ratio = pred_w / pred_h
        prev_ratio = prev_w / prev_h
        
        change_sz = np.maximum(sz / prev_sz, prev_sz / sz)
        change_ratio = np.maximum(ratio / prev_ratio, prev_ratio / ratio)
        
        # Calculate p_ij
        penalty = np.exp(-(change_ratio * change_sz - 1) * self.penalty_k)
        return penalty
    

    def track_frame(self, cls_map, cen_map, reg_map, prev_size):
        """
        Executes the 3-step re-ranking and neighborhood averaging logic.
        """
        l, t, r, b = reg_map[0], reg_map[1], reg_map[2], reg_map[3]
        
        pred_w = l + r
        pred_h = t + b
        
        p_ij = self.calculate_scale_penalty(pred_w, pred_h, prev_size[0], prev_size[1])
        
        penalized_cls = cls_map * cen_map * p_ij
        
        final_score = (1 - self.lambda_d) * penalized_cls + self.lambda_d * self.window
        q_idx = np.argmax(final_score)
        
        q_y, q_x = np.unravel_index(q_idx, (self.feat_size, self.feat_size))
        
        y_min, y_max = max(0, q_y - 1), min(self.feat_size, q_y + 2)
        x_min, x_max = max(0, q_x - 1), min(self.feat_size, q_x + 2)
        
        neighbor_indices = []
        neighbor_scores = []
        
        for y in range(y_min, y_max):
            for x in range(x_min, x_max):
                idx = y * self.feat_size + x
                neighbor_indices.append(idx)
                neighbor_scores.append(penalized_cls[idx])
        
        neighbor_indices = np.array(neighbor_indices)
        neighbor_scores = np.array(neighbor_scores)
        
        actual_k = min(self.k, len(neighbor_indices))
        top_k_relative_idx = np.argsort(neighbor_scores)[-actual_k:]
        
        top_k_global_idx = neighbor_indices[top_k_relative_idx]
        top_k_weights = neighbor_scores[top_k_relative_idx]
        
        top_k_weights = top_k_weights / (np.sum(top_k_weights) + 1e-6)
        
        final_l = np.sum(l[top_k_global_idx] * top_k_weights)
        final_t = np.sum(t[top_k_global_idx] * top_k_weights)
        final_r = np.sum(r[top_k_global_idx] * top_k_weights)
        final_b = np.sum(b[top_k_global_idx] * top_k_weights)
        
        return final_l, final_t, final_r, final_b, q_idx