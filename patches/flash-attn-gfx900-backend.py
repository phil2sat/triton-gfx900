"""GFX900 compatibility backend for Dao-AILab FlashAttention-2.

Raon-1 nano's causal MLA layout uses a dedicated tiled Triton kernel with online
softmax and a custom backward pass. Other FlashAttention API combinations use
the correctness-first PyTorch GPU implementation.
"""

from __future__ import annotations

import math
import os
from typing import Optional, Sequence

import torch
import torch.nn.functional as F

# The upstream Triton FlashAttention kernel is experimental and produces
# incorrect outputs on GFX900 with the pinned Triton build. Keep it opt-in
# until the GFX900 kernel passes the numerical forward/backward tests.
_ENABLE_GFX900_TRITON_FUSED = (
    os.getenv("FLASH_ATTENTION_GFX900_TRITON_FUSED_ENABLE", "FALSE").strip().upper()
    in ("1", "TRUE", "YES", "ON")
)

_LAST_BACKEND = "not-run"

try:
    from flash_attn.flash_attn_triton import FlashAttnFunc as _UpstreamTritonFlashAttnFunc
except Exception as exc:  # pragma: no cover - validated by installer runtime test
    _UpstreamTritonFlashAttnFunc = None
    _TRITON_IMPORT_ERROR = exc
else:
    _TRITON_IMPORT_ERROR = None

try:
    from flash_attn.gfx900_kernel import (
        flash_attn_gfx900_mla as _GFX900MLAAttention,
        supports_gfx900_mla as _supports_gfx900_mla,
    )
except Exception as exc:  # pragma: no cover - exercised by the hardware smoke test
    _GFX900MLAAttention = None
    _supports_gfx900_mla = None
    _GFX900_MLA_IMPORT_ERROR = exc
else:
    _GFX900_MLA_IMPORT_ERROR = None


def get_last_backend() -> str:
    """Return the backend used by the most recent attention call."""
    return _LAST_BACKEND


def _require_gfx900_device(q: torch.Tensor) -> None:
    """Require a real ROCm GFX900 tensor; this backend never falls back to CPU."""
    if torch.version.hip is None:
        raise RuntimeError("The GFX900 FlashAttention backend requires a ROCm PyTorch build")
    if q.device.type != "cuda" or not q.is_cuda:
        raise RuntimeError(
            "The GFX900 FlashAttention backend is GPU-only. Move Q/K/V to a gfx900 CUDA/HIP "
            "device; CPU fallback execution is disabled."
        )
    if not torch.cuda.is_available():
        raise RuntimeError("The GFX900 FlashAttention backend cannot access a ROCm GPU")
    properties = torch.cuda.get_device_properties(q.device)
    architecture = str(getattr(properties, "gcnArchName", "")).split(":", maxsplit=1)[0].lower()
    if architecture != "gfx900":
        raise RuntimeError(
            f"The GFX900 FlashAttention backend requires gfx900, detected {architecture or properties}"
        )


def _validate_qkv(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
    _require_gfx900_device(q)
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, and v must have shape (batch, sequence, heads, head_dim)")
    if q.shape[0] != k.shape[0] or k.shape[:3] != v.shape[:3]:
        raise ValueError("q, k, and v batch/sequence/head dimensions are incompatible")
    if q.shape[-1] != k.shape[-1]:
        raise ValueError("q and k must use the same head dimension")
    if q.device != k.device or k.device != v.device:
        raise ValueError("q, k, and v must be on the same device")
    if q.dtype != k.dtype or k.dtype != v.dtype:
        raise ValueError("q, k, and v must use the same dtype")
    if q.shape[2] % k.shape[2] != 0:
        raise ValueError("The number of query heads must be divisible by the number of KV heads")


def _alibi_bias(
    slopes: Optional[torch.Tensor],
    batch: int,
    heads: int,
    seqlen_q: int,
    seqlen_k: int,
    device: torch.device,
) -> Optional[torch.Tensor]:
    if slopes is None:
        return None
    slopes = slopes.to(device=device, dtype=torch.float32)
    if slopes.ndim == 1:
        if slopes.numel() != heads:
            raise ValueError("alibi_slopes must have one value per query head")
        slopes = slopes.view(1, heads, 1, 1)
    elif slopes.ndim == 2:
        if slopes.shape != (batch, heads):
            raise ValueError("2D alibi_slopes must have shape (batch, heads)")
        slopes = slopes.view(batch, heads, 1, 1)
    else:
        raise ValueError("alibi_slopes must have shape (heads,) or (batch, heads)")

    q_pos = torch.arange(seqlen_q, device=device, dtype=torch.float32) + (seqlen_k - seqlen_q)
    k_pos = torch.arange(seqlen_k, device=device, dtype=torch.float32)
    distance = torch.abs(q_pos[:, None] - k_pos[None, :])
    return -slopes * distance.view(1, 1, seqlen_q, seqlen_k)


def _reference_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Sequence[int] = (-1, -1),
    softcap: float = 0.0,
    alibi_slopes: Optional[torch.Tensor] = None,
    return_attn_probs: bool = False,
):
    """Compute exact attention with FP32 scores and native PyTorch autograd."""
    _validate_qkv(q, k, v)
    if not 0.0 <= float(dropout_p) < 1.0:
        raise ValueError("dropout_p must be in [0, 1)")
    if len(window_size) != 2:
        raise ValueError("window_size must contain (left, right)")

    batch, seqlen_q, heads_q, head_dim = q.shape
    seqlen_k, heads_kv = k.shape[1], k.shape[2]
    scale = float(softmax_scale) if softmax_scale is not None else head_dim ** -0.5

    qf = q.transpose(1, 2).to(torch.float32)
    kf = k.transpose(1, 2).to(torch.float32)
    vf = v.transpose(1, 2).to(torch.float32)
    if heads_q != heads_kv:
        repeat = heads_q // heads_kv
        kf = kf.repeat_interleave(repeat, dim=1)
        vf = vf.repeat_interleave(repeat, dim=1)

    scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale
    q_pos = torch.arange(seqlen_q, device=q.device) + (seqlen_k - seqlen_q)
    k_pos = torch.arange(seqlen_k, device=q.device)
    allowed = torch.ones((seqlen_q, seqlen_k), dtype=torch.bool, device=q.device)

    if causal:
        allowed &= k_pos[None, :] <= q_pos[:, None]
    left, right = int(window_size[0]), int(window_size[1])
    if left >= 0:
        allowed &= k_pos[None, :] >= (q_pos[:, None] - left)
    if right >= 0:
        allowed &= k_pos[None, :] <= (q_pos[:, None] + right)

    if softcap and float(softcap) > 0.0:
        cap = float(softcap)
        scores = cap * torch.tanh(scores / cap)
    alibi = _alibi_bias(alibi_slopes, batch, heads_q, seqlen_q, seqlen_k, q.device)
    if alibi is not None:
        scores = scores + alibi
    scores = scores.masked_fill(~allowed.view(1, 1, seqlen_q, seqlen_k), float("-inf"))

    row_has_key = allowed.any(dim=-1).view(1, 1, seqlen_q, 1)
    safe_scores = torch.where(row_has_key, scores, torch.zeros_like(scores))
    probs = torch.softmax(safe_scores, dim=-1)
    probs = torch.where(row_has_key, probs, torch.zeros_like(probs))
    lse = torch.logsumexp(scores, dim=-1)
    lse = torch.where(row_has_key.squeeze(-1), lse, torch.full_like(lse, float("-inf")))

    probs_for_output = F.dropout(probs, p=float(dropout_p), training=True) if dropout_p else probs
    out = torch.matmul(probs_for_output, vf).transpose(1, 2).to(dtype=q.dtype)
    if return_attn_probs:
        return out, lse, probs
    return out


def _can_use_fused_gfx900_mla(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    dropout_p: float,
    softmax_scale: Optional[float],
    causal: bool,
    window_size: Sequence[int],
    softcap: float,
    alibi_slopes: Optional[torch.Tensor],
    return_attn_probs: bool,
) -> bool:
    """Select the tiled GFX900 kernel for Raon's distinct QK/V dimensions."""
    if _supports_gfx900_mla is None:
        return False
    if not causal or float(dropout_p) != 0.0 or float(softcap) != 0.0:
        return False
    if tuple(window_size) != (-1, -1) or alibi_slopes is not None or return_attn_probs:
        return False
    return bool(_supports_gfx900_mla(q, k, v))


def _can_use_fused_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    dropout_p: float,
    softcap: float,
    window_size: Sequence[int],
    alibi_slopes: Optional[torch.Tensor],
    return_attn_probs: bool,
) -> bool:
    if not _ENABLE_GFX900_TRITON_FUSED:
        return False
    if _UpstreamTritonFlashAttnFunc is None:
        return False
    if not q.is_cuda or q.device.type != "cuda":
        return False
    if q.dtype not in (torch.float16, torch.bfloat16):
        return False
    if k.shape[2] != v.shape[2] or q.shape[2] % k.shape[2] != 0:
        return False
    if q.shape[-1] > 128:
        return False
    if float(dropout_p) != 0.0 or float(softcap) != 0.0:
        return False
    if tuple(window_size) != (-1, -1) or alibi_slopes is not None:
        return False
    if return_attn_probs:
        return False
    # The upstream Triton kernel uses a top-left causal mask. FlashAttention's
    # public API uses bottom-right alignment for unequal sequence lengths.
    if q.shape[1] != k.shape[1]:
        return False
    return True


def _attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Sequence[int] = (-1, -1),
    softcap: float = 0.0,
    alibi_slopes: Optional[torch.Tensor] = None,
    return_attn_probs: bool = False,
):
    global _LAST_BACKEND
    _validate_qkv(q, k, v)
    if _can_use_fused_gfx900_mla(
        q,
        k,
        v,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        softcap=softcap,
        alibi_slopes=alibi_slopes,
        return_attn_probs=return_attn_probs,
    ):
        if _GFX900MLAAttention is None:
            raise RuntimeError(
                "The GFX900 fused MLA kernel could not be imported: "
                f"{_GFX900_MLA_IMPORT_ERROR}"
            )
        _LAST_BACKEND = "triton-gfx900-mla"
        scale = float(softmax_scale) if softmax_scale is not None else q.shape[-1] ** -0.5
        return _GFX900MLAAttention(q, k, v, scale)

    if (
        q.shape[-1] == 192
        and k.shape[-1] == 192
        and v.shape[-1] == 128
        and causal
        and q.shape[1] == k.shape[1]
        and q.shape[2] == k.shape[2]
        and q.dtype in (torch.float16, torch.bfloat16)
    ):
        raise RuntimeError(
            "Raon MLA tensors matched the GFX900 fused-kernel layout, but the "
            "Triton kernel is unavailable or the request uses an unsupported option. "
            "Refusing to allocate the full SDPA/FP32 attention matrix."
        )

    if _can_use_fused_triton(
        q,
        k,
        v,
        dropout_p=dropout_p,
        softcap=softcap,
        window_size=window_size,
        alibi_slopes=alibi_slopes,
        return_attn_probs=return_attn_probs,
    ):
        _LAST_BACKEND = "triton-fused"
        scale = float(softmax_scale) if softmax_scale is not None else q.shape[-1] ** -0.5
        # The upstream Triton kernel is MHA-only. Expand grouped KV heads;
        # autograd sums the gradients back into the original KV head tensors.
        if q.shape[2] != k.shape[2]:
            repeat = q.shape[2] // k.shape[2]
            k = k.repeat_interleave(repeat, dim=2)
            v = v.repeat_interleave(repeat, dim=2)
        return _UpstreamTritonFlashAttnFunc.apply(q.contiguous(), k.contiguous(), v.contiguous(), None, bool(causal), scale)

    _LAST_BACKEND = "pytorch-fp32-gpu"
    return _reference_attention(
        q,
        k,
        v,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        softcap=softcap,
        alibi_slopes=alibi_slopes,
        return_attn_probs=return_attn_probs,
    )


def flash_attn_func(
    q,
    k,
    v,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    softcap=0.0,
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
):
    del deterministic
    return _attention(
        q, k, v,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        softcap=softcap,
        alibi_slopes=alibi_slopes,
        return_attn_probs=return_attn_probs,
    )


def flash_attn_qkvpacked_func(
    qkv,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    softcap=0.0,
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
):
    if qkv.ndim != 5 or qkv.shape[2] != 3:
        raise ValueError("qkv must have shape (batch, sequence, 3, heads, head_dim)")
    return flash_attn_func(
        qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2],
        dropout_p, softmax_scale, causal, window_size, softcap,
        alibi_slopes, deterministic, return_attn_probs,
    )


def flash_attn_kvpacked_func(
    q,
    kv,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    softcap=0.0,
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
):
    if kv.ndim != 5 or kv.shape[2] != 2:
        raise ValueError("kv must have shape (batch, sequence, 2, heads, head_dim)")
    return flash_attn_func(
        q, kv[:, :, 0], kv[:, :, 1],
        dropout_p, softmax_scale, causal, window_size, softcap,
        alibi_slopes, deterministic, return_attn_probs,
    )


def _varlen_attention(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    *,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    softcap=0.0,
    alibi_slopes=None,
    return_attn_probs=False,
):
    _require_gfx900_device(q)
    if q.device != k.device or k.device != v.device:
        raise ValueError("Variable-length q, k, and v must be on the same GFX900 device")
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError("Variable-length q, k, and v must be rank-3 tensors")
    q_offsets = cu_seqlens_q.detach().to(device="cpu", dtype=torch.int64).tolist()
    k_offsets = cu_seqlens_k.detach().to(device="cpu", dtype=torch.int64).tolist()
    if len(q_offsets) != len(k_offsets) or len(q_offsets) < 2:
        raise ValueError("cu_seqlens_q and cu_seqlens_k must describe the same batch")

    outputs = []
    lse_parts = []
    prob_parts = []
    for batch_index, (q0, q1, k0, k1) in enumerate(zip(q_offsets[:-1], q_offsets[1:], k_offsets[:-1], k_offsets[1:])):
        slopes = alibi_slopes
        if slopes is not None and slopes.ndim == 2:
            slopes = slopes[batch_index]
        result = _attention(
            q[q0:q1].unsqueeze(0),
            k[k0:k1].unsqueeze(0),
            v[k0:k1].unsqueeze(0),
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            softcap=softcap,
            alibi_slopes=slopes,
            return_attn_probs=return_attn_probs,
        )
        if return_attn_probs:
            out_i, lse_i, probs_i = result
            lse_parts.append(lse_i.squeeze(0))
            prob_parts.append(probs_i.squeeze(0))
        else:
            out_i = result
        outputs.append(out_i.squeeze(0))

    out = torch.cat(outputs, dim=0) if outputs else q.new_empty((0, q.shape[1], v.shape[-1]))
    if not return_attn_probs:
        return out
    lse = torch.cat(lse_parts, dim=-1) if lse_parts else torch.empty((q.shape[1], 0), device=q.device, dtype=torch.float32)
    return out, lse, prob_parts


def flash_attn_varlen_func(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    softcap=0.0,
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
    block_table=None,
):
    del max_seqlen_q, max_seqlen_k, deterministic
    if block_table is not None:
        raise NotImplementedError("GFX900 FlashAttention does not yet support paged varlen block_table")
    return _varlen_attention(
        q, k, v, cu_seqlens_q, cu_seqlens_k,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        softcap=softcap,
        alibi_slopes=alibi_slopes,
        return_attn_probs=return_attn_probs,
    )


def flash_attn_varlen_qkvpacked_func(
    qkv,
    cu_seqlens,
    max_seqlen,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    softcap=0.0,
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
):
    if qkv.ndim != 4 or qkv.shape[1] != 3:
        raise ValueError("qkv must have shape (total, 3, heads, head_dim)")
    return flash_attn_varlen_func(
        qkv[:, 0], qkv[:, 1], qkv[:, 2], cu_seqlens, cu_seqlens,
        max_seqlen, max_seqlen,
        dropout_p, softmax_scale, causal, window_size, softcap,
        alibi_slopes, deterministic, return_attn_probs, None,
    )


def flash_attn_varlen_kvpacked_func(
    q,
    kv,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    softcap=0.0,
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
):
    if kv.ndim != 4 or kv.shape[1] != 2:
        raise ValueError("kv must have shape (total_k, 2, heads_k, head_dim)")
    return flash_attn_varlen_func(
        q, kv[:, 0], kv[:, 1], cu_seqlens_q, cu_seqlens_k,
        max_seqlen_q, max_seqlen_k, dropout_p, softmax_scale, causal,
        window_size, softcap, alibi_slopes, deterministic, return_attn_probs, None,
    )


def _apply_rotary_torch(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    interleaved: bool,
) -> torch.Tensor:
    """Apply rotary embeddings using PyTorch operations, without an extra GPU kernel."""
    batch, seqlen, heads, head_dim = x.shape
    rotary_dim = int(cos.shape[-1]) * 2
    if rotary_dim > head_dim or rotary_dim % 2:
        raise ValueError("rotary dimension must be even and no larger than the head dimension")
    positions = positions.to(device=x.device, dtype=torch.long)
    if positions.shape != (batch, seqlen):
        raise ValueError("rotary positions must have shape (batch, sequence)")
    if positions.numel() and int(positions.max().item()) >= cos.shape[0]:
        raise ValueError("rotary_cos/rotary_sin do not cover the requested cache positions")

    cos_rows = cos.to(device=x.device, dtype=torch.float32).index_select(0, positions.reshape(-1))
    sin_rows = sin.to(device=x.device, dtype=torch.float32).index_select(0, positions.reshape(-1))
    cos_rows = cos_rows.view(batch, seqlen, 1, -1)
    sin_rows = sin_rows.view(batch, seqlen, 1, -1)
    x_rot = x[..., :rotary_dim].to(torch.float32)
    if interleaved:
        cos_full = cos_rows.repeat_interleave(2, dim=-1)
        sin_full = sin_rows.repeat_interleave(2, dim=-1)
        even = x_rot[..., ::2]
        odd = x_rot[..., 1::2]
        rotated = torch.stack((-odd, even), dim=-1).flatten(-2)
    else:
        cos_full = torch.cat((cos_rows, cos_rows), dim=-1)
        sin_full = torch.cat((sin_rows, sin_rows), dim=-1)
        first, second = x_rot.chunk(2, dim=-1)
        rotated = torch.cat((-second, first), dim=-1)
    rotated = x_rot * cos_full + rotated * sin_full
    if rotary_dim == head_dim:
        return rotated.to(dtype=x.dtype)
    return torch.cat((rotated.to(dtype=x.dtype), x[..., rotary_dim:]), dim=-1)


def flash_attn_with_kvcache(
    q,
    k_cache,
    v_cache,
    k=None,
    v=None,
    rotary_cos=None,
    rotary_sin=None,
    cache_seqlens=None,
    cache_batch_idx=None,
    cache_leftpad=None,
    block_table=None,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    softcap=0.0,
    rotary_interleaved=True,
    alibi_slopes=None,
    num_splits=0,
    return_softmax_lse=False,
):
    del num_splits
    _require_gfx900_device(q)
    if k_cache.device != q.device or v_cache.device != q.device:
        raise ValueError("Q, K cache, and V cache must be on the same GFX900 device")
    if (rotary_cos is None) != (rotary_sin is None):
        raise ValueError("rotary_cos and rotary_sin must be provided together")
    if (k is None) != (v is None):
        raise ValueError("k and v must either both be provided or both be omitted")
    if k is not None and (k.device != q.device or v.device != q.device):
        raise ValueError("Q, K, and V must be on the same GFX900 device")

    batch = q.shape[0]
    if cache_seqlens is None:
        if k is None:
            lengths = [k_cache.shape[1]] * batch if block_table is None else [block_table.shape[1] * k_cache.shape[1]] * batch
        else:
            lengths = [0] * batch
    elif isinstance(cache_seqlens, int):
        lengths = [int(cache_seqlens)] * batch
    else:
        lengths = cache_seqlens.detach().to(device="cpu", dtype=torch.int64).tolist()

    batch_indices = list(range(batch)) if cache_batch_idx is None else cache_batch_idx.detach().to(device="cpu", dtype=torch.int64).tolist()
    leftpads = [0] * batch if cache_leftpad is None else cache_leftpad.detach().to(device="cpu", dtype=torch.int64).tolist()

    if rotary_cos is not None:
        cache_positions = torch.tensor(lengths, device=q.device, dtype=torch.long)
        if causal or tuple(window_size) != (-1, -1):
            q_positions = cache_positions[:, None] + torch.arange(q.shape[1], device=q.device)[None, :]
        else:
            q_positions = cache_positions[:, None].expand(batch, q.shape[1])
        q = _apply_rotary_torch(q, rotary_cos, rotary_sin, q_positions, bool(rotary_interleaved))
        if k is not None:
            k_positions = cache_positions[:, None] + torch.arange(k.shape[1], device=k.device)[None, :]
            k = _apply_rotary_torch(k, rotary_cos, rotary_sin, k_positions, bool(rotary_interleaved))

    if k is not None:
        for b in range(batch):
            cache_row = int(batch_indices[b])
            start = int(lengths[b])
            for token in range(k.shape[1]):
                logical = start + token
                if block_table is None:
                    physical = int(leftpads[b]) + logical
                    k_cache[cache_row, physical] = k[b, token]
                    v_cache[cache_row, physical] = v[b, token]
                else:
                    page_size = k_cache.shape[1]
                    page = logical // page_size
                    offset = logical % page_size
                    physical_block = int(block_table[b, page].item())
                    k_cache[physical_block, offset] = k[b, token]
                    v_cache[physical_block, offset] = v[b, token]
            lengths[b] += k.shape[1]

    outputs = []
    lse_outputs = []
    for b in range(batch):
        length = int(lengths[b])
        if block_table is None:
            row = int(batch_indices[b])
            start = int(leftpads[b])
            kb = k_cache[row, start : start + length]
            vb = v_cache[row, start : start + length]
        else:
            page_size = k_cache.shape[1]
            page_count = math.ceil(length / page_size)
            page_ids = block_table[b, :page_count].to(dtype=torch.long, device=k_cache.device)
            kb = k_cache.index_select(0, page_ids).reshape(-1, *k_cache.shape[2:])[:length]
            vb = v_cache.index_select(0, page_ids).reshape(-1, *v_cache.shape[2:])[:length]
        result = _reference_attention(
            q[b : b + 1], kb.unsqueeze(0), vb.unsqueeze(0),
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            softcap=softcap,
            alibi_slopes=alibi_slopes[b : b + 1] if alibi_slopes is not None and alibi_slopes.ndim == 2 else alibi_slopes,
            return_attn_probs=return_softmax_lse,
        )
        if return_softmax_lse:
            out_b, lse_b, _ = result
            lse_outputs.append(lse_b)
        else:
            out_b = result
        outputs.append(out_b)
    out = torch.cat(outputs, dim=0)
    if return_softmax_lse:
        return out, torch.cat(lse_outputs, dim=0)
    return out
