"""Attention fallbacks that avoid third-party CUDA kernels."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def sdpa_varlen_qkvpacked(
    qkv: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """PyTorch-SDPA equivalent of ``flash_attn_varlen_qkvpacked_func``.

    Args:
        qkv: Packed tensor with shape ``[total, 3, heads, head_dim]``.
        cu_seqlens: Cumulative sequence boundaries with shape ``[batch + 1]``.

    Returns:
        Packed attention output with shape ``[total, heads, head_dim]``.

    This implementation loops only over scenes, not tokens. ZIL public inference
    uses one scene per request, so the fallback still dispatches one fused SDPA
    operation while avoiding the external FlashAttention-2 extension.
    """
    if qkv.ndim != 4 or qkv.shape[1] != 3:
        raise ValueError(f"Expected qkv [total, 3, heads, dim], got {tuple(qkv.shape)}")
    boundaries = cu_seqlens.detach().cpu().tolist()
    if len(boundaries) < 2 or boundaries[0] != 0 or boundaries[-1] != len(qkv):
        raise ValueError("Invalid cumulative sequence boundaries")

    outputs = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        if end <= start:
            continue
        query, key, value = qkv[start:end].unbind(dim=1)
        query = query.transpose(0, 1).unsqueeze(0)
        key = key.transpose(0, 1).unsqueeze(0)
        value = value.transpose(0, 1).unsqueeze(0)
        output = F.scaled_dot_product_attention(
            query,
            key,
            value,
            dropout_p=dropout_p,
            scale=softmax_scale,
        )
        outputs.append(output.squeeze(0).transpose(0, 1))
    if not outputs:
        return qkv.new_empty((0, qkv.shape[2], qkv.shape[3]))
    return torch.cat(outputs, dim=0)
