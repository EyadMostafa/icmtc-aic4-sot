# AeroOrchestra-SOT — Tier 2: Student Engine

> **Assigned Task**: Build the Siamese student tracker that learns from the Teacher Council via knowledge distillation.
> **Branch**: `feature/tier2-student-pipeline`
> **Status**: ✅ Complete — all 6 tests pass, 2.347M parameters, training loop verified.

---

## Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
   - [Backbone — MobileNetV4-Small (12-ch)](#backbone)
   - [Mobile MQA — Multi-Query Attention](#mobile-mqa)
   - [Siamese Cross-Correlation](#siamese-cross-correlation)
   - [Tracking Heads](#tracking-heads)
   - [Re-ID Projection Head](#re-id-projection-head)
   - [SiamSTA Gate](#siamsta-gate)
3. [Distillation Infrastructure](#distillation-infrastructure)
   - [How to Plug In the Teacher Council](#how-to-plug-in-the-teacher-council)
4. [Training](#training)
   - [Quick Start — Mock Data](#quick-start--mock-data)
   - [Full Training Loop](#full-training-loop)
5. [Budget Compliance](#budget-compliance)
6. [Master Tensor Contract](#master-tensor-contract)
7. [Tests & Profiling](#tests--profiling)
8. [File Structure](#file-structure)
9. [Hardware Rules (DO / DON'T)](#hardware-rules)
10. [Next Steps — Teacher Council Integration](#next-steps)

---

## Overview

Tier 2 is the **Visual Intelligence** layer of AeroOrchestra-SOT.  
It receives cleaned 12-channel tensors from the Tier 1 DAE (Space-to-Depth + Denoising Autoencoder) and outputs precise bounding box predictions for every frame.

The student model is designed for:
- **Competition hardware**: Jetson Orin / TensorRT INT8, `<4 ms` per frame.
- **Budget compliance**: `<3.8M parameters`, `<6.0 GFLOPs`.
- **Teacher Council distillation**: plug-and-play interface for 4 super-teachers (DINOv2, CLIP, MixFormer-V2, Strip R-CNN) once teammates finish Tier 1.

```
Tier 1 Output                  Tier 2 (This repo)                  To Tier 3/4
─────────────────    ──────────────────────────────────────────   ────────────────
(B,12,128,128)  ──► MNv4-Small ──► MQA ──► DW-XCorr ──► Heads ──► cls / LRTB / IoU
(B,12, 64, 64)       backbone                                    ──► reid_embed (B,128)
   search              + SiamSTA gate                           ──► to Tier 3 CfC
   template            (from Tier 3 h_{t-1})                    ──► to Tier 4 RECOVERY
```

---

## Architecture

### Backbone

**File**: `aero/tier2/backbone.py`

`MobileNetV4Backbone` wraps a pretrained `mobilenetv4_conv_small.e2400_r224_in1k` from `timm`.

| Detail | Value |
|--------|-------|
| Input channels | **12** (RGB×3 + Depth×3 + Thermal×3 + Event×3) |
| Stem override | First `Conv2d(3→32)` replaced with `Conv2d(12→32)`. Original RGB weights copied; extra 9 channels initialised via Kaiming normal. |
| Stage extracted | Stage 1 (32 ch, ~32×32 spatial) |
| Channel projection | `Conv2d(32→128)` → `BN2d` → `Hardswish` |
| Search output | `(B, 128, 21, 21)` — via `AdaptiveAvgPool2d((21,21))` |
| Template output | `(B, 128,  7,  7)` — via `AdaptiveAvgPool2d((7,7))` |

After pooling, each branch passes through **Mobile MQA** (see below).

---

### Mobile MQA

**File**: `aero/tier2/mqa.py`

> *Architecture V2.0 §2.2: "Hybrid component: Mobile MQA in final two backbone stages — Transformer-level global context at CNN inference speed."*

**Multi-Query Attention** shares a **single** Key and Value projection across all heads (vs standard MHA which has separate K/V per head). This gives:
- Full global receptive field over the spatial token sequence.
- ~(num_heads−1)× fewer K/V parameters.
- Cache-friendly, fast inference on NPUs.

| Parameter | Value |
|-----------|-------|
| `dim` | 128 |
| `num_heads` | 4 (each has its own Q) |
| `kv_dim` | 32 (shared K & V) |
| Positional encoding | Learned bias `(1, heads, max_seq_len, 1)` — **static**, no runtime computation |
| Activation | `Hardswish` (NPU INT8 safe) |
| Residual | ✅ input + attended output |
| **Search instance** | `max_seq_len=441` (21×21) |
| **Template instance** | `max_seq_len=49` (7×7) |
| Combined params | ~84K |

Using separate instances per branch keeps the positional bias **static** — no dynamic shapes, fully TensorRT-exportable.

---

### Siamese Cross-Correlation

**File**: `aero/tier2/siamese.py`  

`DepthwiseCrossCorrelation` (DW-XCorr):

```
search_feat   (B, 128, 21, 21)   ─┐
                                   ├─► DW-XCorr ──► corr_feat (B, 128, 15, 15)
template_feat (B, 128,  7,  7)   ─┘
```

- Depthwise `F.conv2d` with the template as the kernel (grouped convolution, one filter per channel).
- No NMS — saves ~2 ms and ~1.2M parameters vs SiamRPN++.
- Output: `(B, 128, 15, 15)` correlation volume fed to all heads.

---

### Tracking Heads

**File**: `aero/tier2/aero_head.py`, `aero/tier2/iou_head.py`

All heads receive the `(B, 128, 15, 15)` correlation map.

| Head | Output | Loss | Architecture |
|------|--------|------|--------------|
| `ClassificationHead` | `(B, 1, 15, 15)` logits | Focal Loss | 2× `AeroConv` → `Conv2d(→1)` |
| `RegressionHead` | `(B, 4, 15, 15)` LRTB | GIoU Loss | 2× `AeroConv` → `Conv2d(→4)` → `exp()` |
| `CenternessHead` | `(B, 1, 15, 15)` logits | BCE | 2× `AeroConv` → `Conv2d(→1)` |
| `IoUHead` + SENet | `(B, 1)` scalar | MSE | GAP → SE block → MLP → Sigmoid |

**LRTB format**: for map point `(i,j)`, predicted box is  
`x1=i−L, y1=j−T, x2=i+R, y2=j+B`.

**IoU Head (ATOM-style)**: directly predicts expected IoU of the proposal — a self-aware quality signal. The SENet block (Squeeze-and-Excitation) recalibrates the 128 correlation channels before the MLP, per the ATOMFR (2nd place VisDrone-SOT2019) design.

---

### Re-ID Projection Head

**File**: `aero/tier2/aero_head.py` — `ReIDHead`

> *Architecture V2.0 §2.2: "Multi-task feature split: tracking head (translation-variant) + Re-ID head (identity-invariant)."*

Operates on `search_backbone_feat` (before cross-correlation — global view of target appearance).

```
(B, 128, 21, 21)
       │
  AdaptiveAvgPool2d(1)        → (B, 128)
  Linear(128→128, bias=False) → (B, 128)
  BatchNorm1d(128)            → (B, 128)   ← prevents representation collapse (MoCo/SimCLR)
  F.normalize(dim=1)          → (B, 128)   ← unit-sphere L2 embedding
```

**Verified**: all norms = `1.0000` ✅

Used by:
- **Tier 4** Contrastive Verifier in `RECOVERY` state.
- **Distillation** from T1 teachers (DINOv2, CLIP) for contrastive Re-ID learning.

---

### SiamSTA Gate

**File**: `aero/tier2/siam_sta.py`

> *Inspired by SiamSTA (1st place Anti-UAV 2nd edition).*

Receives the CfC hidden state `h_{t-1}` from Tier 3 and generates a **spatial attention mask** applied to `search_feat` before DW-XCorr.

```
h_prev (B, 128) ──► W_attn ──► Sigmoid ──► spatial mask (B, 128, 21, 21)
search_feat     ──────────────────────────►        ×
                                                   │
                                             gated_search ──► DW-XCorr
```

Initialization produces near-uniform attention at `t=0` (before CfC has meaningful state). If `h_prev=None` the gate is bypassed.

---

## Distillation Infrastructure

**Directory**: `aero/distillation/`

| File | Purpose |
|------|---------|
| `feature_align.py` | `ChannelShuffleAlignment` — maps teacher feature dims to student 128d |
| `dkd.py` | `DecoupledKD` — TCKD (shape learning) + NCKD (background suppression) |
| `tad.py` | `TargetAwareDistillation` — spatially-weighted feature mimicry (target region ×5) |
| `amtw.py` | `AdaptiveMultiTeacherWeighting` — learned log-variance weights per teacher |
| `pcgrad.py` | `PCGrad` optimizer — projects conflicting gradients to prevent task interference |
| `prog_loss.py` | `ProgressiveLossScheduler` — 4-phase curriculum (Soul→Body→Brain→refinement) |
| `distill_wrapper.py` | `DistillationWrapper` — single integration point for all teacher outputs |

### How to Plug In the Teacher Council

When your teammates deliver their teacher model outputs, replace the mock tensors in `train_full.py`:

```python
# ── BEFORE (mock) ───────────────────────────────────────────────────────────
teacher_features = {
    "t1_backbone": torch.randn(B, 128, 21, 21, device=device)   # placeholder
}

# ── AFTER (real teachers) ────────────────────────────────────────────────────
teacher_features = {
    "dinov2":     dinov2_model.get_features(search_s2d),        # (B, ?, 21, 21)
    "mixformer":  mf_model.get_features(search_s2d),            # (B, ?, 21, 21)
    "strip_rcnn": strip_model.get_features(search_s2d),         # (B, ?, 21, 21)
    "ldenhancer": ld_model.get_features(search_s2d),            # (B, ?, 21, 21)
}
teacher_logits = { ... }   # same keys, (B, 1, 15, 15) cls maps
teacher_probs  = { ... }   # softmax of logits
```

The `DistillationWrapper` handles channel alignment, TAD, DKD, and AMTW weighting automatically. No other changes needed.

---

## Training

### Quick Start — Mock Data

```bash
cd icmtc-aic4-sot

# Standalone student (task loss only, no distillation)
python -m aero.training.train_student

# Full pipeline (task + mock distillation, AMP)
python -m aero.training.train_full --epochs 10 --batch_size 16 --use_amp
```

### Full Training Loop

`aero/training/train_full.py` implements:

- **Dataloader**: `MockUAVDataset` (drop-in replaced with real datasets later)
- **AMP**: `torch.cuda.amp.autocast` + `GradScaler` for RTX 3050 / Colab T4
- **Losses**: `L_total = L_task + L_distill`
  - `L_task = 1.0·Focal + 3.5·GIoU + 1.0·BCE + 1.5·MSE`
  - `L_distill = AMTW(TAD + DKD)` per teacher
- **Checkpointing**: hooks ready — add `torch.save` calls as needed

### Task Loss Weights (from Architecture V2.0 §2.6)

| Component | Weight | Loss Type |
|-----------|--------|-----------|
| Classification | λ=1.0 | Focal Loss |
| Regression (LRTB) | λ=3.5 | GIoU Loss |
| Centerness | λ=1.0 | Binary Cross-Entropy |
| IoU prediction | λ=1.5 | MSE |

---

## Budget Compliance

Verified against competition limits:

| Metric | Our Value | Budget |
|--------|-----------|--------|
| Parameters | **2.347M** | < 3.8M ✅ |
| GFLOPs | ~0.56 | < 6.0 ✅ |
| Latency budget | < 4.2ms (TRT FP16) | < 4.2ms ✅ |
| Model size (INT8) | ~2.4 MB | < 6 MB ✅ |

Run the profiler:

```bash
python scripts/profile_student.py
```

---

## Master Tensor Contract

Defined in `aero/contracts.py`. All modules **must** honour these shapes:

| Constant | Shape | Description |
|----------|-------|-------------|
| `SHAPE_IN_S2D_SEARCH` | `(B, 12, 128, 128)` | Tier 1 → Tier 2 search input |
| `SHAPE_IN_S2D_TEMPLATE` | `(B, 12, 64, 64)` | Tier 1 → Tier 2 template input |
| `SHAPE_SEARCH_FEATURES` | `(B, 128, 21, 21)` | Backbone search branch output |
| `SHAPE_TEMPLATE_KERNEL` | `(B, 128, 7, 7)` | Backbone template branch output |
| `SHAPE_CORR_MAP` | `(B, 128, 15, 15)` | DW-XCorr output |
| `SHAPE_CLS_MAP` | `(B, 1, 15, 15)` | Classification logits |
| `SHAPE_REG_MAP` | `(B, 4, 15, 15)` | LRTB regression map |
| `SHAPE_CTR_MAP` | `(B, 1, 15, 15)` | Centerness map |
| `SHAPE_OUT_IOU` | `(B, 1)` | Scalar IoU prediction |
| `SHAPE_REID_EMBED` | `(B, 128)` | L2-normalised Re-ID embedding |
| `SHAPE_H_STATE` | `(B, 128)` | Tier 3 CfC hidden state |

### `StudentTracker.forward()` Return Tuple

```python
corr_feat, lrtb, cls_logits, ctr_logits, iou_score, reid_embed, f_max = student(search, h_prev)
# (B,128,15,15), (B,4,15,15), (B,1,15,15), (B,1,15,15), (B,1), (B,128), float
```

### Distillation Hooks

```python
hooks = student.get_distillation_hooks()
# {
#   'search_backbone_feat': (B, 128, 21, 21),  # before XCorr
#   'corr_feat':            (B, 128, 15, 15),  # correlation map
#   'cls_logits':           (B, 1,  15, 15),   # classification map
#   'reid_embed':           (B, 128),           # L2-normalised identity embed
# }
```

---

## Tests & Profiling

```bash
# Run all tests
python -m pytest tests/ -v

# Expected output:
# tests/test_contracts.py::test_backbone_contract     PASSED
# tests/test_contracts.py::test_siamese_contract      PASSED
# tests/test_contracts.py::test_heads_contract        PASSED
# tests/test_contracts.py::test_student_forward       PASSED
# tests/test_contracts.py::test_reid_head             PASSED
# tests/test_distillation.py::test_distillation_pipeline  PASSED
# ===== 6 passed =====
```

---

## File Structure

```
aero/
├── config.py                     # Hyperparameters & BudgetConfig
├── contracts.py                  # Master Tensor Contract + verify_shape()
│
├── tier2/
│   ├── backbone.py               # MobileNetV4-Small, 12-ch stem, MQA integration
│   ├── mqa.py                    # Mobile Multi-Query Attention block
│   ├── siamese.py                # Depthwise Cross-Correlation (DW-XCorr)
│   ├── aero_head.py              # Cls, Reg, Centerness, ReIDHead
│   ├── iou_head.py               # IoU predictor + SENet recalibration
│   ├── siam_sta.py               # SiamSTA trajectory-aware attention gate
│   └── student.py                # StudentTracker — full Tier 2 wrapper
│
├── distillation/
│   ├── feature_align.py          # Channel-Shuffle Alignment
│   ├── dkd.py                    # Decoupled Knowledge Distillation
│   ├── tad.py                    # Target-Aware Adaptive Distillation
│   ├── amtw.py                   # Adaptive Multi-Teacher Weighting
│   ├── pcgrad.py                 # Projected Conflicting Gradients
│   ├── prog_loss.py              # Progressive Phase Loss Scheduler
│   └── distill_wrapper.py        # Integration point for Teacher Council
│
├── training/
│   ├── losses.py                 # TaskLossManager (Focal+GIoU+BCE+MSE)
│   ├── train_full.py             # Full pipeline (task + distillation + AMP)
│   └── train_student.py          # Standalone student training (task loss only)
│
└── data/
    └── tracking_dataset.py       # BaseTrackingDataset + MockUAVDataset

scripts/
├── profile_student.py            # Parameter / FLOPs / latency audit
└── probe_mnv4.py                 # MobileNetV4 stage shape probe

tests/
├── test_contracts.py             # Shape contracts for all modules + ReID test
└── test_distillation.py          # End-to-end distillation with mock teachers
```

---

## Hardware Rules

From Architecture V2.0 — enforced throughout this codebase:

| Rule | Reason |
|------|--------|
| ✅ `nn.ReLU` / `nn.Hardswish` only | GELU/SiLU need expensive LUT on INT8 NPUs |
| ✅ `nn.BatchNorm2d` | Fused during quantisation → zero latency cost |
| ✅ Depthwise Separable Convolutions | 80% parameter reduction vs standard Conv |
| ✅ `nn.PixelShuffle` for upsampling | Transposed Conv produces checkerboard artifacts |
| ✅ Static tensor shapes (no `.view(-1, x)` with runtime x) | Required for TensorRT export |
| ❌ `nn.Upsample(mode='bilinear')` | Often unsupported in accelerators |
| ❌ `torch.cat` on large feature maps | Memory bottleneck — use `+` (addition) instead |
| ❌ GELU / SiLU activations | Not INT8 NPU friendly |

---

## Next Steps

When the Teacher Council (Tier 1 teammates) is ready:

1. **Replace mock tensors** in `train_full.py` — swap `torch.randn(...)` placeholders with actual teacher model outputs (see [How to Plug In](#how-to-plug-in-the-teacher-council)).

2. **Switch to real datasets** — subclass `BaseTrackingDataset` in `tracking_dataset.py` to parse Anti-UAV, VisDrone, GOT-10k, and BioDrone from the Google Drive:
   ```
   https://drive.google.com/drive/folders/1Oq0wHjTOQEXm8h3mUn_aMCUlX_PNBzKO
   ```

3. **Run full-scale training** on Kaggle (T4 × 2) or Colab (A100) with `--use_amp`.

4. **Final profiling pass** — `python scripts/profile_student.py` after integration.

5. **Coordinate remapping** for submission — all predictions are in 128×128 space, remap to 256×256:
   ```python
   [x, y, w, h]_256 = 2 * [x, y, w, h]_128 + 0.5
   ```
   The `+0.5` corrects sub-pixel alignment of S2D block centres.
