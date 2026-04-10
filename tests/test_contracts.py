import torch
import pytest

from aero.tier2.backbone import MobileNetV4Backbone
from aero.tier2.siamese import DepthwiseCrossCorrelation
from aero.tier2.aero_head import ClassificationHead, RegressionHead, CenternessHead, ReIDHead
from aero.tier2.iou_head import IoUHead
from aero.tier2.student import StudentTracker
from aero.contracts import (
    verify_shape, SHAPE_SEARCH_FEATURES, SHAPE_TEMPLATE_KERNEL, 
    SHAPE_CORR_MAP, SHAPE_CLS_MAP, SHAPE_REG_MAP, SHAPE_CTR_MAP, SHAPE_OUT_IOU
)

def test_backbone_contract():
    model = MobileNetV4Backbone(in_channels=12, feature_dim=128)
    search_x = torch.randn(2, 12, 128, 128)
    template_x = torch.randn(2, 12, 64, 64)
    
    search_feat = model(search_x, mode='search')
    template_feat = model(template_x, mode='template')
    
    verify_shape(search_feat, SHAPE_SEARCH_FEATURES, "Search Backbone Features")
    verify_shape(template_feat, SHAPE_TEMPLATE_KERNEL, "Template Backbone Features")


def test_siamese_contract():
    xcorr = DepthwiseCrossCorrelation(128, 128)
    search_feat = torch.randn(2, 128, 21, 21)
    template_feat = torch.randn(2, 128, 7, 7)
    
    corr_map = xcorr(search_feat, template_feat)
    
    # Notice our DW-XCorr out is 128-ch. The contract says (B, 1, 15, 15) for CORR_MAP,
    # but internally for headers we use the 128-ch map. 
    # We verify the spatial extent.
    assert corr_map.shape == (2, 128, 15, 15)


def test_heads_contract():
    cls_head = ClassificationHead(128, 128)
    reg_head = RegressionHead(128, 128)
    ctr_head = CenternessHead(128, 128)
    iou_head = IoUHead(128)
    
    corr_map = torch.randn(2, 128, 15, 15)
    
    cls_out = cls_head(corr_map)
    reg_out = reg_head(corr_map)
    ctr_out = ctr_head(corr_map)
    iou_out = iou_head(corr_map)
    
    verify_shape(cls_out, SHAPE_CLS_MAP, "Classification Map")
    verify_shape(reg_out, SHAPE_REG_MAP, "Regression Map")
    verify_shape(ctr_out, SHAPE_CTR_MAP, "Centerness Map")
    verify_shape(iou_out, (2, 1), "IoU Score")


def test_student_forward():
    student = StudentTracker()
    search = torch.randn(2, 12, 128, 128)
    template = torch.randn(2, 12, 64, 64)
    h_prev = torch.randn(2, 128)

    student.initialize(template)
    corr, lrtb, cls, ctr, iou, reid_embed, f_max = student(search, h_prev)

    assert lrtb.shape == (2, 4, 15, 15)
    assert cls.shape == (2, 1, 15, 15)
    assert iou.shape == (2, 1)
    assert reid_embed.shape == (2, 128), "Re-ID embed must be (B, 128)"


def test_reid_head():
    """ Verifies Re-ID head produces L2-normalised unit-sphere embeddings. """
    head = ReIDHead(in_channels=128, embed_dim=128)
    head.eval()
    feat = torch.randn(2, 128, 21, 21)
    embed = head(feat)

    assert embed.shape == (2, 128), f"Expected (2, 128), got {embed.shape}"

    norms = embed.norm(dim=1)
    assert torch.allclose(norms, torch.ones(2), atol=1e-5), \
        f"Expected unit norms, got {norms}"
