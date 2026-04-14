import torch
import torch.nn as nn
import torch.nn.functional as F

class SiamCARLoss(nn.Module):
    """
    SiamCAR Multi-Task Loss Function.
    Combines:
    1. Classification (Cross-Entropy)
    2. Regression (IOU Loss) - Weighted by Lambda 2 (3.0)
    3. Center-ness (BCE) - Weighted by Lambda 1 (1.0)
    """
    def __init__(self, lambda_cen=1.0, lambda_reg=3.0):
        super(SiamCARLoss, self).__init__()
        self.lambda_cen = lambda_cen
        self.lambda_reg = lambda_reg
        
        # Standard Cross Entropy for the classification branch
        self.cls_loss = nn.CrossEntropyLoss(reduction='mean')
        # BCE with Logits for center-ness to improve numerical stability
        self.cen_loss = nn.BCEWithLogitsLoss(reduction='none')

    def _iou_loss(self, pred, target):
        """
        Calculates IOU Loss for (l, t, r, b) vectors.
        L_iou = 1 - IOU
        """
        # Predicted and Target areas
        # Width = l + r, Height = t + b
        pred_w = pred[:, 0] + pred[:, 2]
        pred_h = pred[:, 1] + pred[:, 3]
        target_w = target[:, 0] + target[:, 2]
        target_h = target[:, 1] + target[:, 3]

        pred_area = pred_w * pred_h
        target_area = target_w * target_h

        # Intersection width and height
        inter_w = torch.min(pred[:, 0], target[:, 0]) + torch.min(pred[:, 2], target[:, 2])
        inter_h = torch.min(pred[:, 1], target[:, 1]) + torch.min(pred[:, 3], target[:, 3])

        # Clamp to avoid negative areas
        inter_area = inter_w.clamp(min=0) * inter_h.clamp(min=0)
        union_area = pred_area + target_area - inter_area
        
        iou = inter_area / union_area.clamp(min=1e-6)
        return -torch.log(iou.clamp(min=1e-6)) # Or 1 - iou

    def forward(self, out_cls, out_cen, out_reg, labels, reg_target, cen_target):
        """
        Args:
            out_cls: [B, 2, 25, 25] (Classification logits)
            out_cen: [B, 1, 25, 25] (Centerness logits)
            out_reg: [B, 4, 25, 25] (l, t, r, b predictions)
            labels:  [B, 25, 25]    (0: BG, 1: FG)
            reg_target: [B, 4, 25, 25] (GT distances)
            cen_target: [B, 1, 25, 25] (GT centerness score)
        """
        # 1. Classification Loss (Computed on the full grid)
        loss_cls = self.cls_loss(out_cls, labels)

        # 2. Foreground Masking (Indicator Function I(t))
        pos_mask = (labels > 0).view(-1)
        pos_idx = torch.nonzero(pos_mask).squeeze(1)

        if pos_idx.numel() > 0:
            # Flatten predictions and targets to [Batch*H*W, Channels]
            out_cen_flat = out_cen.permute(0, 2, 3, 1).reshape(-1, 1)
            out_reg_flat = out_reg.permute(0, 2, 3, 1).reshape(-1, 4)
            
            cen_gt_flat = cen_target.permute(0, 2, 3, 1).reshape(-1, 1)
            reg_gt_flat = reg_target.permute(0, 2, 3, 1).reshape(-1, 4)

            # Filter for foreground only
            out_cen_pos = out_cen_flat[pos_idx]
            out_reg_pos = out_reg_flat[pos_idx]
            cen_gt_pos = cen_gt_flat[pos_idx]
            reg_gt_pos = reg_gt_flat[pos_idx]

            # 3. Regression Loss (IOU)
            loss_reg = self._iou_loss(out_reg_pos, reg_gt_pos).mean()

            # 4. Center-ness Loss (BCE)
            loss_cen = self.cen_loss(out_cen_pos, cen_gt_pos).mean()
        else:
            # Fallback if no foreground pixels are found in the batch
            loss_reg = out_reg.sum() * 0.0
            loss_cen = out_cen.sum() * 0.0

        # 5. Final Weighted Sum
        # L = L_cls + 1.0 * L_cen + 3.0 * L_reg
        total_loss = loss_cls + self.lambda_cen * loss_cen + self.lambda_reg * loss_reg

        return {
            'total_loss': total_loss,
            'loss_cls': loss_cls,
            'loss_reg': loss_reg,
            'loss_cen': loss_cen
        }