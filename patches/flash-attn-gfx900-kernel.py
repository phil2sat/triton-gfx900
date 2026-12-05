"""Memory-efficient Triton MLA attention for AMD GFX900.

This kernel is specialized for Raon-1 nano's 192-wide Q/K and 128-wide V heads.
It uses FP32 online softmax and tiled forward/backward passes; the full attention
score matrix is never materialized in global memory.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

# Q/K are 192 wide; two power-of-two chunks avoid padding the dot products to 256.
_QK_SPLIT_A = 128
_QK_SPLIT_B = 64

# Tile sizes and warps are tunable per GPU/power limit: run tools/tune_mla_blocks.py and
# export FLASH_ATTENTION_GFX900_MLA_BLOCKS="BLOCK_M,BLOCK_N,NUM_WARPS" (for example "32,32,4").
# Default measured with tools/tune_mla_blocks.py on a WX 9100 (gfx900) at a 110 W limit,
# seqlen 4096 / 4 heads: 16,16,4 took 344 ms vs 388 ms for the previous 16,32,4. Larger
# BLOCK_M needs more than the 64 KB of shared memory; 8 warps were much slower.
MLA_BLOCK_M = 16
MLA_BLOCK_N = 16
MLA_NUM_WARPS = 4


def parse_block_override(text):
    """Parse "BLOCK_M,BLOCK_N,NUM_WARPS" and validate it."""
    parts = [part.strip() for part in text.split(",")]
    if len(parts) != 3:
        raise ValueError(
            "FLASH_ATTENTION_GFX900_MLA_BLOCKS must look like 'BLOCK_M,BLOCK_N,NUM_WARPS'"
        )
    block_m, block_n, num_warps = (int(part) for part in parts)
    for name, value in (("BLOCK_M", block_m), ("BLOCK_N", block_n)):
        if value < 16 or value & (value - 1):
            raise ValueError(f"{name} must be a power of two >= 16, got {value}")
    if num_warps not in (1, 2, 4, 8):
        raise ValueError(f"NUM_WARPS must be 1, 2, 4 or 8, got {num_warps}")
    return block_m, block_n, num_warps


_BLOCK_OVERRIDE = os.environ.get("FLASH_ATTENTION_GFX900_MLA_BLOCKS", "").strip()
if _BLOCK_OVERRIDE:
    MLA_BLOCK_M, MLA_BLOCK_N, MLA_NUM_WARPS = parse_block_override(_BLOCK_OVERRIDE)


@triton.jit
def _mla_forward_kernel(
    Q,
    K,
    V,
    O,
    LSE,
    SEQ_LEN: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    QK_DIM: tl.constexpr,
    V_DIM: tl.constexpr,
    SOFTMAX_SCALE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_QK_A: tl.constexpr,
    BLOCK_QK_B: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    query_block = tl.program_id(0)
    head = tl.program_id(1)
    batch = tl.program_id(2)

    query_positions = query_block * BLOCK_M + tl.arange(0, BLOCK_M)
    key_positions = tl.arange(0, BLOCK_N)
    # The Q/K width is split into two power-of-two chunks (192 = 128 + 64) so no
    # padded, always-zero channels are loaded or multiplied.
    qk_channels_a = tl.arange(0, BLOCK_QK_A)
    qk_channels_b = BLOCK_QK_A + tl.arange(0, BLOCK_QK_B)
    value_channels = tl.arange(0, BLOCK_V)
    valid_queries = query_positions < SEQ_LEN

    q_rows = ((batch * SEQ_LEN + query_positions[:, None]) * NUM_HEADS + head) * QK_DIM
    q_a = tl.load(
        Q + q_rows + qk_channels_a[None, :],
        mask=valid_queries[:, None] & (qk_channels_a[None, :] < QK_DIM),
        other=0.0,
    ).to(tl.float32)
    q_b = tl.load(
        Q + q_rows + qk_channels_b[None, :],
        mask=valid_queries[:, None] & (qk_channels_b[None, :] < QK_DIM),
        other=0.0,
    ).to(tl.float32)

    running_max = tl.full((BLOCK_M,), float("-inf"), tl.float32)
    running_sum = tl.zeros((BLOCK_M,), tl.float32)
    accumulator = tl.zeros((BLOCK_M, BLOCK_V), tl.float32)

    # Causal early exit: keys beyond the last query of this block are fully masked, so
    # skipping them is exact. Out-of-range keys inside the last block stay masked below.
    key_end = (query_block + 1) * BLOCK_M
    for key_start in range(0, key_end, BLOCK_N):
        current_keys = key_start + key_positions
        valid_keys = current_keys < SEQ_LEN
        k_rows = ((batch * SEQ_LEN + current_keys[:, None]) * NUM_HEADS + head) * QK_DIM
        v_rows = ((batch * SEQ_LEN + current_keys[:, None]) * NUM_HEADS + head) * V_DIM

        k_a = tl.load(
            K + k_rows + qk_channels_a[None, :],
            mask=valid_keys[:, None] & (qk_channels_a[None, :] < QK_DIM),
            other=0.0,
        ).to(tl.float32)
        k_b = tl.load(
            K + k_rows + qk_channels_b[None, :],
            mask=valid_keys[:, None] & (qk_channels_b[None, :] < QK_DIM),
            other=0.0,
        ).to(tl.float32)
        v = tl.load(
            V + v_rows + value_channels[None, :],
            mask=valid_keys[:, None] & (value_channels[None, :] < V_DIM),
            other=0.0,
        ).to(tl.float32)

        scores = (
            tl.dot(q_a, tl.trans(k_a)) + tl.dot(q_b, tl.trans(k_b))
        ) * SOFTMAX_SCALE
        causal_mask = (
            valid_queries[:, None]
            & valid_keys[None, :]
            & (current_keys[None, :] <= query_positions[:, None])
        )
        scores = tl.where(causal_mask, scores, float("-inf"))

        block_max = tl.max(scores, axis=1)
        next_max = tl.maximum(running_max, block_max)
        next_max = tl.where(valid_queries, next_max, 0.0)

        rescale = tl.where(
            valid_queries,
            tl.exp(running_max - next_max),
            0.0,
        )
        probabilities = tl.where(
            causal_mask,
            tl.exp(scores - next_max[:, None]),
            0.0,
        )

        block_sum = tl.sum(probabilities, axis=1)
        accumulator = (
            accumulator * rescale[:, None]
            + tl.dot(probabilities, v)
        )
        running_sum = running_sum * rescale + block_sum
        running_max = next_max

    safe_sum = tl.where(valid_queries, running_sum, 1.0)
    output = accumulator / safe_sum[:, None]
    log_sum_exp = tl.where(
        valid_queries,
        running_max + tl.log(safe_sum),
        0.0,
    )

    output_offsets = (
        ((batch * SEQ_LEN + query_positions[:, None]) * NUM_HEADS + head) * V_DIM
        + value_channels[None, :]
    )
    tl.store(
        O + output_offsets,
        output,
        mask=valid_queries[:, None] & (value_channels[None, :] < V_DIM),
    )
    lse_offsets = (batch * NUM_HEADS + head) * SEQ_LEN + query_positions
    tl.store(LSE + lse_offsets, log_sum_exp, mask=valid_queries)


@triton.jit
def _mla_backward_query_kernel(
    Q,
    K,
    V,
    O,
    DO,
    LSE,
    DQ,
    SEQ_LEN: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    QK_DIM: tl.constexpr,
    V_DIM: tl.constexpr,
    SOFTMAX_SCALE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_QK_A: tl.constexpr,
    BLOCK_QK_B: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    query_block = tl.program_id(0)
    head = tl.program_id(1)
    batch = tl.program_id(2)

    query_positions = query_block * BLOCK_M + tl.arange(0, BLOCK_M)
    key_positions = tl.arange(0, BLOCK_N)
    qk_channels_a = tl.arange(0, BLOCK_QK_A)
    qk_channels_b = BLOCK_QK_A + tl.arange(0, BLOCK_QK_B)
    value_channels = tl.arange(0, BLOCK_V)
    valid_queries = query_positions < SEQ_LEN

    q_rows = ((batch * SEQ_LEN + query_positions[:, None]) * NUM_HEADS + head) * QK_DIM
    value_offsets = (
        ((batch * SEQ_LEN + query_positions[:, None]) * NUM_HEADS + head) * V_DIM
        + value_channels[None, :]
    )
    lse_offsets = (batch * NUM_HEADS + head) * SEQ_LEN + query_positions

    q_a = tl.load(
        Q + q_rows + qk_channels_a[None, :],
        mask=valid_queries[:, None] & (qk_channels_a[None, :] < QK_DIM),
        other=0.0,
    ).to(tl.float32)
    q_b = tl.load(
        Q + q_rows + qk_channels_b[None, :],
        mask=valid_queries[:, None] & (qk_channels_b[None, :] < QK_DIM),
        other=0.0,
    ).to(tl.float32)
    output = tl.load(
        O + value_offsets,
        mask=valid_queries[:, None] & (value_channels[None, :] < V_DIM),
        other=0.0,
    ).to(tl.float32)
    grad_output = tl.load(
        DO + value_offsets,
        mask=valid_queries[:, None] & (value_channels[None, :] < V_DIM),
        other=0.0,
    ).to(tl.float32)
    lse = tl.load(LSE + lse_offsets, mask=valid_queries, other=0.0)
    delta = tl.sum(grad_output * output, axis=1)

    grad_q_a = tl.zeros((BLOCK_M, BLOCK_QK_A), tl.float32)
    grad_q_b = tl.zeros((BLOCK_M, BLOCK_QK_B), tl.float32)

    # Causal early exit: keys beyond the last query of this block are fully masked.
    key_end = (query_block + 1) * BLOCK_M
    for key_start in range(0, key_end, BLOCK_N):
        current_keys = key_start + key_positions
        valid_keys = current_keys < SEQ_LEN
        k_rows = ((batch * SEQ_LEN + current_keys[:, None]) * NUM_HEADS + head) * QK_DIM
        v_rows = ((batch * SEQ_LEN + current_keys[:, None]) * NUM_HEADS + head) * V_DIM
        k_a = tl.load(
            K + k_rows + qk_channels_a[None, :],
            mask=valid_keys[:, None] & (qk_channels_a[None, :] < QK_DIM),
            other=0.0,
        ).to(tl.float32)
        k_b = tl.load(
            K + k_rows + qk_channels_b[None, :],
            mask=valid_keys[:, None] & (qk_channels_b[None, :] < QK_DIM),
            other=0.0,
        ).to(tl.float32)
        v = tl.load(
            V + v_rows + value_channels[None, :],
            mask=valid_keys[:, None] & (value_channels[None, :] < V_DIM),
            other=0.0,
        ).to(tl.float32)

        scores = (
            tl.dot(q_a, tl.trans(k_a)) + tl.dot(q_b, tl.trans(k_b))
        ) * SOFTMAX_SCALE
        causal_mask = (
            valid_queries[:, None]
            & valid_keys[None, :]
            & (current_keys[None, :] <= query_positions[:, None])
        )
        scores = tl.where(causal_mask, scores, float("-inf"))
        probabilities = tl.where(
            causal_mask,
            tl.exp(scores - lse[:, None]),
            0.0,
        )
        grad_probabilities = tl.dot(grad_output, tl.trans(v))
        grad_scores = probabilities * (
            grad_probabilities - delta[:, None]
        )
        grad_q_a += tl.dot(grad_scores, k_a) * SOFTMAX_SCALE
        grad_q_b += tl.dot(grad_scores, k_b) * SOFTMAX_SCALE

    tl.store(
        DQ + q_rows + qk_channels_a[None, :],
        grad_q_a,
        mask=valid_queries[:, None] & (qk_channels_a[None, :] < QK_DIM),
    )
    tl.store(
        DQ + q_rows + qk_channels_b[None, :],
        grad_q_b,
        mask=valid_queries[:, None] & (qk_channels_b[None, :] < QK_DIM),
    )


@triton.jit
def _mla_backward_key_value_kernel(
    Q,
    K,
    V,
    O,
    DO,
    LSE,
    DK,
    DV,
    SEQ_LEN: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    QK_DIM: tl.constexpr,
    V_DIM: tl.constexpr,
    SOFTMAX_SCALE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_QK_A: tl.constexpr,
    BLOCK_QK_B: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    key_block = tl.program_id(0)
    head = tl.program_id(1)
    batch = tl.program_id(2)

    key_positions = key_block * BLOCK_N + tl.arange(0, BLOCK_N)
    query_positions = tl.arange(0, BLOCK_M)
    qk_channels_a = tl.arange(0, BLOCK_QK_A)
    qk_channels_b = BLOCK_QK_A + tl.arange(0, BLOCK_QK_B)
    value_channels = tl.arange(0, BLOCK_V)
    valid_keys = key_positions < SEQ_LEN

    k_rows = ((batch * SEQ_LEN + key_positions[:, None]) * NUM_HEADS + head) * QK_DIM
    v_offsets = (
        ((batch * SEQ_LEN + key_positions[:, None]) * NUM_HEADS + head) * V_DIM
        + value_channels[None, :]
    )
    k_a = tl.load(
        K + k_rows + qk_channels_a[None, :],
        mask=valid_keys[:, None] & (qk_channels_a[None, :] < QK_DIM),
        other=0.0,
    ).to(tl.float32)
    k_b = tl.load(
        K + k_rows + qk_channels_b[None, :],
        mask=valid_keys[:, None] & (qk_channels_b[None, :] < QK_DIM),
        other=0.0,
    ).to(tl.float32)
    v = tl.load(
        V + v_offsets,
        mask=valid_keys[:, None] & (value_channels[None, :] < V_DIM),
        other=0.0,
    ).to(tl.float32)

    grad_k_a = tl.zeros((BLOCK_N, BLOCK_QK_A), tl.float32)
    grad_k_b = tl.zeros((BLOCK_N, BLOCK_QK_B), tl.float32)
    grad_v = tl.zeros((BLOCK_N, BLOCK_V), tl.float32)

    # Causal early exit: queries before the first key of this block see none of its keys.
    query_begin = (key_block * BLOCK_N) // BLOCK_M * BLOCK_M
    for query_start in range(query_begin, SEQ_LEN, BLOCK_M):
        current_queries = query_start + query_positions
        valid_queries = current_queries < SEQ_LEN
        q_rows = (
            ((batch * SEQ_LEN + current_queries[:, None]) * NUM_HEADS + head) * QK_DIM
        )
        query_value_offsets = (
            ((batch * SEQ_LEN + current_queries[:, None]) * NUM_HEADS + head) * V_DIM
            + value_channels[None, :]
        )
        lse_offsets = (batch * NUM_HEADS + head) * SEQ_LEN + current_queries

        q_a = tl.load(
            Q + q_rows + qk_channels_a[None, :],
            mask=valid_queries[:, None] & (qk_channels_a[None, :] < QK_DIM),
            other=0.0,
        ).to(tl.float32)
        q_b = tl.load(
            Q + q_rows + qk_channels_b[None, :],
            mask=valid_queries[:, None] & (qk_channels_b[None, :] < QK_DIM),
            other=0.0,
        ).to(tl.float32)
        output = tl.load(
            O + query_value_offsets,
            mask=valid_queries[:, None] & (value_channels[None, :] < V_DIM),
            other=0.0,
        ).to(tl.float32)
        grad_output = tl.load(
            DO + query_value_offsets,
            mask=valid_queries[:, None] & (value_channels[None, :] < V_DIM),
            other=0.0,
        ).to(tl.float32)
        lse = tl.load(LSE + lse_offsets, mask=valid_queries, other=0.0)
        delta = tl.sum(grad_output * output, axis=1)

        scores = (
            tl.dot(q_a, tl.trans(k_a)) + tl.dot(q_b, tl.trans(k_b))
        ) * SOFTMAX_SCALE
        causal_mask = (
            valid_queries[:, None]
            & valid_keys[None, :]
            & (key_positions[None, :] <= current_queries[:, None])
        )
        scores = tl.where(causal_mask, scores, float("-inf"))
        probabilities = tl.where(
            causal_mask,
            tl.exp(scores - lse[:, None]),
            0.0,
        )

        grad_probabilities = tl.dot(grad_output, tl.trans(v))
        grad_scores = probabilities * (
            grad_probabilities - delta[:, None]
        )
        grad_k_a += tl.dot(tl.trans(grad_scores), q_a) * SOFTMAX_SCALE
        grad_k_b += tl.dot(tl.trans(grad_scores), q_b) * SOFTMAX_SCALE
        grad_v += tl.dot(tl.trans(probabilities), grad_output)

    tl.store(
        DK + k_rows + qk_channels_a[None, :],
        grad_k_a,
        mask=valid_keys[:, None] & (qk_channels_a[None, :] < QK_DIM),
    )
    tl.store(
        DK + k_rows + qk_channels_b[None, :],
        grad_k_b,
        mask=valid_keys[:, None] & (qk_channels_b[None, :] < QK_DIM),
    )
    tl.store(
        DV + v_offsets,
        grad_v,
        mask=valid_keys[:, None] & (value_channels[None, :] < V_DIM),
    )


class _GFX900MLAAttention(torch.autograd.Function):
    """Autograd wrapper for tiled causal MLA attention."""

    @staticmethod
    def forward(ctx, q, k, v, softmax_scale):
        if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
            raise ValueError("Q, K, and V must use [batch, sequence, heads, dim] layout")
        if q.shape[:3] != k.shape[:3] or k.shape[:3] != v.shape[:3]:
            raise ValueError("GFX900 MLA attention requires matching batch/sequence/head dimensions")
        if q.shape[-1] != 192 or k.shape[-1] != 192 or v.shape[-1] != 128:
            raise ValueError("GFX900 MLA attention requires Q/K dimensions 192 and V dimension 128")
        if q.dtype not in (torch.float16, torch.bfloat16):
            raise TypeError("GFX900 MLA attention supports FP16 and BF16 inputs")
        if q.device.type != "cuda" or k.device != q.device or v.device != q.device:
            raise ValueError("Q, K, and V must be on the same GFX900 GPU")
        if q.shape[1] < 1:
            raise ValueError("GFX900 MLA attention requires a non-empty sequence")

        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()

        batch, sequence, heads, qk_dim = q.shape
        value_dim = v.shape[-1]
        if qk_dim != _QK_SPLIT_A + _QK_SPLIT_B:
            raise ValueError("The Q/K channel split must add up to the Q/K width")
        output = torch.empty(
            (batch, sequence, heads, value_dim),
            device=q.device,
            dtype=q.dtype,
        )
        logsumexp = torch.empty(
            (batch, heads, sequence),
            device=q.device,
            dtype=torch.float32,
        )

        block_m = MLA_BLOCK_M
        block_n = MLA_BLOCK_N
        block_qk_a = _QK_SPLIT_A
        block_qk_b = _QK_SPLIT_B
        block_v = 128
        grid = (triton.cdiv(sequence, block_m), heads, batch)
        _mla_forward_kernel[grid](
            q,
            k,
            v,
            output,
            logsumexp,
            sequence,
            heads,
            qk_dim,
            value_dim,
            float(softmax_scale),
            block_m,
            block_n,
            block_qk_a,
            block_qk_b,
            block_v,
            num_warps=MLA_NUM_WARPS,
        )

        ctx.save_for_backward(q, k, v, output, logsumexp)
        ctx.softmax_scale = float(softmax_scale)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        q, k, v, output, logsumexp = ctx.saved_tensors
        grad_output = grad_output.contiguous()

        batch, sequence, heads, qk_dim = q.shape
        value_dim = v.shape[-1]
        grad_q = torch.empty_like(q)
        grad_k = torch.empty_like(k)
        grad_v = torch.empty_like(v)

        block_m = MLA_BLOCK_M
        block_n = MLA_BLOCK_N
        block_qk_a = _QK_SPLIT_A
        block_qk_b = _QK_SPLIT_B
        block_v = 128
        grid_q = (triton.cdiv(sequence, block_m), heads, batch)
        grid_k = (triton.cdiv(sequence, block_n), heads, batch)

        _mla_backward_query_kernel[grid_q](
            q,
            k,
            v,
            output,
            grad_output,
            logsumexp,
            grad_q,
            sequence,
            heads,
            qk_dim,
            value_dim,
            ctx.softmax_scale,
            block_m,
            block_n,
            block_qk_a,
            block_qk_b,
            block_v,
            num_warps=MLA_NUM_WARPS,
        )
        _mla_backward_key_value_kernel[grid_k](
            q,
            k,
            v,
            output,
            grad_output,
            logsumexp,
            grad_k,
            grad_v,
            sequence,
            heads,
            qk_dim,
            value_dim,
            ctx.softmax_scale,
            block_m,
            block_n,
            block_qk_a,
            block_qk_b,
            block_v,
            num_warps=MLA_NUM_WARPS,
        )
        return grad_q, grad_k, grad_v, None


def flash_attn_gfx900_mla(q, k, v, softmax_scale=None):
    """Run fused causal MLA attention for the Raon-1 nano head dimensions."""
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** -0.5
    return _GFX900MLAAttention.apply(q, k, v, float(softmax_scale))


def supports_gfx900_mla(q, k, v) -> bool:
    """Return whether tensors match the currently implemented fused MLA layout."""
    return (
        q.ndim == 4
        and k.ndim == 4
        and v.ndim == 4
        and q.shape[:3] == k.shape[:3] == v.shape[:3]
        and q.shape[-1] == 192
        and k.shape[-1] == 192
        and v.shape[-1] == 128
        and q.shape[1] == k.shape[1]
        and q.shape[2] == k.shape[2]
        and q.dtype in (torch.float16, torch.bfloat16)
        and q.dtype == k.dtype == v.dtype
        and q.device == k.device == v.device
    )
