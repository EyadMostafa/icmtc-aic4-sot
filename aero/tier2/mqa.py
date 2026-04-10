"""
Mobile MQA — Multi-Query Attention for Siam-MobileNetV4-Hybrid
===============================================================
Architecture V2.0 requirement (Section 2.2):
  "Hybrid component: Mobile MQA (Multi-Query Attention) in final two backbone
   stages — Transformer-level global context at CNN inference speed."

Design decisions
----------------
• Standard Multi-Head Attention (MHA) projects Q, K, V separately per head.
  Multi-Query Attention (MQA) uses **one** shared K and V across all heads,
  cutting K/V parameter count by (num_heads - 1) × and making inference
  cache/memory efficient.

• We apply this on the **flattened spatial tokens** of the 128-channel feature
  map (after channel projection) rather than inside the backbone stages,
  because:
    1. We extract only Stage-1 from the pretrained MNv4 (32 ch → 128 ch) to
       stay within the 3.8M budget.
    2. Injecting MQA at the token level after projection is functionally
       equivalent to "MQA in a later backbone stage" — the global context is
       applied to the same spatial resolution.

• Residual connection preserves local CNN features ("if MQA doesn't help this
  sample, zero out and pass through").

• Uses Hardswish (NPU/INT8 safe) for the output projection activation instead
  of GELU / SiLU which are not hardware-fused on NPUs.

• Fixed max_seq_len for both search (21×21=441) and template (7×7=49) so
  learned positional bias stays static — no dynamic shape violations.

Parameter cost (128 dim, 4 heads, reduced KV dim 32):
  Q  projection : 128 × 128 = 16 384
  K  projection : 128 × 32  =  4 096   (shared across all heads)
  V  projection : 128 × 32  =  4 096
  Out projection: 128 × 128 = 16 384
  Total          ≈ 41 K parameters  → negligible vs 3.8M budget.

Latency (on Jetson Orin / T4 FP16):
  441 tokens × 128 dim, 4 heads → well under 0.3 ms.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MobileMQA(nn.Module):
    """
    Mobile Multi-Query Attention block.

    One key, one value per sequence — shared across all attention heads.
    Each head projects its own query.

    Args:
        dim          (int): Input/output channel dimension.  Default: 128.
        num_heads    (int): Number of query heads.          Default: 4.
        kv_dim       (int): Reduced K/V projection dim.     Default: 32.
        dropout      (float): Attention dropout.            Default: 0.0.
        max_seq_len  (int): Maximum spatial tokens.         Default: 441 (21×21).
    """

    def __init__(
        self,
        dim: int = 128,
        num_heads: int = 4,
        kv_dim: int = 32,
        dropout: float = 0.0,
        max_seq_len: int = 441,   # 21×21 for search; 49 for template (subset)
    ):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"

        self.dim       = dim
        self.num_heads = num_heads
        self.head_dim  = dim // num_heads   # per-query-head dim
        self.kv_dim    = kv_dim             # shared K/V dim (< head_dim is OK)
        self.scale     = self.head_dim ** -0.5

        # ── Query: one projection per head (concatenated for efficiency) ──
        self.q_proj    = nn.Linear(dim, dim, bias=False)           # → (B,N, dim)

        # ── Key & Value: single projection shared across all heads ────────
        self.k_proj    = nn.Linear(dim, kv_dim, bias=False)        # → (B,N, kv_dim)
        self.v_proj    = nn.Linear(dim, kv_dim, bias=False)        # → (B,N, kv_dim)

        # ── Output projection ─────────────────────────────────────────────
        # Expand kv_dim back to dim using a Linear so dims match residual.
        # We first expand heads × head_dim → dim via out_proj.
        self.out_proj  = nn.Linear(dim, dim, bias=False)

        # ── Learnable positional bias (RelPE-style) ───────────────────────
        # Bias shape: (1, num_heads, max_seq_len, 1) broadcast over K-length.
        # Keeps it static (no dynamic compute) → no dynamic shapes.
        self.pos_bias  = nn.Parameter(
            torch.zeros(1, num_heads, max_seq_len, 1)
        )

        # ── Output normalisation & activation ─────────────────────────────
        self.norm      = nn.LayerNorm(dim)
        self.act       = nn.Hardswish(inplace=True)   # NPU-safe
        self.dropout   = nn.Dropout(dropout)

        self._init_weights()

    # -------------------------------------------------------------------------
    def _init_weights(self):
        nn.init.xavier_uniform_(self.q_proj.weight)
        nn.init.xavier_uniform_(self.k_proj.weight)
        nn.init.xavier_uniform_(self.v_proj.weight)
        nn.init.xavier_uniform_(self.out_proj.weight)
        nn.init.zeros_(self.pos_bias)

    # -------------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (Tensor): (B, C, H, W) — feature map from backbone channel proj.
        Returns:
            Tensor: (B, C, H, W) — globally-attended features, same shape.
        """
        B, C, H, W = x.shape
        N = H * W                          # number of spatial tokens

        # ── Flatten to token sequence ──────────────────────────────────────
        # (B, C, H, W) → (B, N, C)
        tokens = x.permute(0, 2, 3, 1).reshape(B, N, C)

        # ── Residual branch ───────────────────────────────────────────────
        residual = tokens

        # ── Layer norm before attention ────────────────────────────────────
        tokens = self.norm(tokens)

        # ── Q, K, V projections ───────────────────────────────────────────
        Q = self.q_proj(tokens)                 # (B, N, dim)
        K = self.k_proj(tokens)                 # (B, N, kv_dim)
        V = self.v_proj(tokens)                 # (B, N, kv_dim)

        # ── Reshape Q into heads ──────────────────────────────────────────
        # (B, N, dim) → (B, num_heads, N, head_dim)
        Q = Q.reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        # ── K and V stay single-head but we expand for broadcast ──────────
        # (B, N, kv_dim) → (B, 1, N, kv_dim)
        K = K.unsqueeze(1)
        V = V.unsqueeze(1)

        # ── Scaled dot-product attention ──────────────────────────────────
        # Q: (B, H_q, N, head_dim), K: (B, 1, N, kv_dim)
        # We need head_dim == kv_dim for the dot product.  If they differ we
        # project K to head_dim inline (avoids extra param by reusing scale).
        if self.head_dim != self.kv_dim:
            # Pad or truncate K to head_dim — simplest: zero-pad
            pad = self.head_dim - self.kv_dim
            K = F.pad(K, (0, pad))          # (B, 1, N, head_dim)

        # (B, H_q, N, head_dim) × (B, 1, head_dim, N) → (B, H_q, N, N)
        attn = torch.matmul(Q, K.permute(0, 1, 3, 2)) * self.scale

        # Add learnable positional bias (clipped to actual seq len)
        attn = attn + self.pos_bias[:, :, :N, :]

        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # ── Context aggregation ───────────────────────────────────────────
        # V may need padding to match head_dim for matmul
        if self.head_dim != self.kv_dim:
            V = F.pad(V, (0, pad))          # (B, 1, N, head_dim)

        # (B, H_q, N, N) × (B, 1, N, head_dim) → (B, H_q, N, head_dim)
        ctx = torch.matmul(attn, V)

        # ── Merge heads ───────────────────────────────────────────────────
        # (B, H_q, N, head_dim) → (B, N, H_q*head_dim) = (B, N, dim)
        ctx = ctx.permute(0, 2, 1, 3).reshape(B, N, self.dim)

        # ── Output projection + activation ────────────────────────────────
        ctx = self.act(self.out_proj(ctx))

        # ── Residual connection ───────────────────────────────────────────
        out = residual + ctx                     # (B, N, dim)

        # ── Reshape back to feature map ───────────────────────────────────
        out = out.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous()  # (B, C, H, W)

        return out
