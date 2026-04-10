import torch
import torch.nn as nn
import torch.nn.functional as F
from aero.config import StudentConfig

class FocalLoss(nn.Module):
    """
    Focal Loss for dense object detection / binary classification.
    L = -alpha * (1 - p)^gamma * log(p)
    """
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        """
        logits: (B, 1, H, W) continuous logits
        targets: (B, 1, H, W) binary targets {0, 1}
        """
        bce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        pt = torch.exp(-bce_loss)  # pt is the probability of the true class
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        
        # Only compute mean over the spatial and batch dimensions
        return focal_loss.mean()


class GIoULoss(nn.Module):
    """
    Generalized Intersection over Union loss.
    L = 1 - GIoU
    """
    def __init__(self):
        super().__init__()

    def forward(self, pred_boxes, target_boxes, weight_map=None):
        """
        pred_boxes: (B, 4, H, W) -> [l, t, r, b]
        target_boxes: (B, 4, H, W) -> [l, t, r, b]
        weight_map: (B, 1, H, W) mask indicating foreground (where GT exists)
        """
        # (Assuming ltrb format for both)
        pred_l, pred_t, pred_r, pred_b = pred_boxes.chunk(4, dim=1)
        target_l, target_t, target_r, target_b = target_boxes.chunk(4, dim=1)

        pred_w = pred_l + pred_r
        pred_h = pred_t + pred_b
        target_w = target_l + target_r
        target_h = target_t + target_b

        # Intersection
        inter_w = torch.min(pred_l, target_l) + torch.min(pred_r, target_r)
        inter_h = torch.min(pred_t, target_t) + torch.min(pred_b, target_b)
        inter_area = torch.clamp(inter_w, min=0) * torch.clamp(inter_h, min=0)

        # Union
        pred_area = pred_w * pred_h
        target_area = target_w * target_h
        union_area = pred_area + target_area - inter_area + 1e-6

        iou = inter_area / union_area

        # Enclosing box
        enclose_w = torch.max(pred_l, target_l) + torch.max(pred_r, target_r)
        enclose_h = torch.max(pred_t, target_t) + torch.max(pred_b, target_b)
        enclose_area = torch.clamp(enclose_w, min=0) * torch.clamp(enclose_h, min=0) + 1e-6

        # GIoU
        giou = iou - (enclose_area - union_area) / enclose_area
        loss = 1.0 - giou

        if weight_map is not None:
            loss = (loss * weight_map).sum() / (weight_map.sum() + 1e-6)
        else:
            loss = loss.mean()
            
        return loss


class CenternessLoss(nn.Module):
    """
    Centerness Loss using BCE.
    Trains the network to down-weight predictions far from the target center.
    """
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(reduction='none')

    def forward(self, pred_logits, gt_lrtb, weight_map=None):
        """
        pred_logits: (B, 1, H, W)
        gt_lrtb: (B, 4, H, W) -> [l, t, r, b] distances
        """
        l, t, r, b = gt_lrtb.chunk(4, dim=1)
        
        # Compute true centerness from GT geometry
        centerness_h = torch.min(l, r) / torch.clamp(torch.max(l, r), min=1e-6)
        centerness_v = torch.min(t, b) / torch.clamp(torch.max(t, b), min=1e-6)
        gt_centerness = torch.sqrt(torch.clamp(centerness_h * centerness_v, min=0))

        loss = self.bce(pred_logits, gt_centerness)
        
        if weight_map is not None:
            loss = (loss * weight_map).sum() / (weight_map.sum() + 1e-6)
        else:
            loss = loss.mean()
            
        return loss


class TaskLossManager(nn.Module):
    """ Manager that computes the combined task loss. """
    def __init__(self, config=StudentConfig):
        super().__init__()
        self.config = config
        self.cls_loss = FocalLoss()
        self.reg_loss = GIoULoss()
        self.ctr_loss = CenternessLoss()
        self.iou_loss = nn.MSELoss()

    def forward(self, preds, targets):
        """
        preds: (cls_logits, reg_lrtb, ctr_logits, iou_score)
        targets: (gt_cls, gt_lrtb, gt_weight_map, gt_iou)
        """
        cls_p, reg_p, ctr_p, iou_p = preds
        gt_cls, gt_lrtb, gt_weight, gt_iou = targets
        
        l_cls = self.cls_loss(cls_p, gt_cls)
        l_reg = self.reg_loss(reg_p, gt_lrtb, gt_weight)
        l_ctr = self.ctr_loss(ctr_p, gt_lrtb, gt_weight)
        l_iou = self.iou_loss(iou_p, gt_iou)
        
        total_loss = (self.config.LAMBDA_CLS * l_cls + 
                      self.config.LAMBDA_REG * l_reg + 
                      self.config.LAMBDA_CTR * l_ctr + 
                      self.config.LAMBDA_IOU * l_iou)
                      
        return total_loss, {'cls': l_cls.item(), 'reg': l_reg.item(), 'ctr': l_ctr.item(), 'iou': l_iou.item()}
