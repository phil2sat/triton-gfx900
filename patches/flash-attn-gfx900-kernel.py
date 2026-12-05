"""Memory-efficient Triton MLA attention for AMD GFX900.

This kernel is specialized for Raon-1 nano's 192-wide Q/K and 128-wide V heads.
It uses FP32 online softmax and tiled forward/backward passes; the full attention
score matrix is never materialized in global memory.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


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
    BLOCK_QK: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    query_block = tl.program_id(0)
    head = tl.program_id(1)
    batch = tl.program_id(2)

    query_positions = query_block * BLOCK_M + tl.arange(0, BLOCK_M)
    key_positions = tl.arange(0, BLOCK_N)
    qk_channels = tl.arange(0, BLOCK_QK)
    value_channels = tl.arange(0, BLOCK_V)
    valid_queries = query_positions < SEQ_LEN

    q_offsets = (
        ((batch * SEQ_LEN + query_positions[:, None]) * NUM_HEADS + head) * QK_DIM
        + qk_channels[None, :]
    )
    q = tl.load(
        Q + q_offsets,
        mask=valid_queries[:, None] & (qk_channels[None, :] < QK_DIM),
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
        k_offsets = (
            ((batch * SEQ_LEN + current_keys[:, None]) * NUM_HEADS + head) * QK_DIM
            + qk_channels[None, :]
        )
        v_offsets = (
            ((batch * SEQ_LEN + current_keys[:, None]) * NUM_HEADS + head) * V_DIM
            + value_channels[None, :]
        )

        k = tl.load(
            K + k_offsets,
            mask=(current_keys[:, None] < SEQ_LEN)
            & (qk_channels[None, :] < QK_DIM),
            other=0.0,
        ).to(tl.float32)
        v = tl.load(
            V + v_offsets,
            mask=(current_keys[:, None] < SEQ_LEN)
            & (value_channels[None, :] < V_DIM),
            other=0.0,
        ).to(tl.float32)

        scores = tl.dot(q, tl.trans(k)) * SOFTMAX_SCALE
        causal_mask = (
            valid_queries[:, None]
            & (current_keys[None, :] < SEQ_LEN)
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
    BLOCK_QK: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    query_block = tl.program_id(0)
    head = tl.program_id(1)
    batch = tl.program_id(2)

    query_positions = query_block * BLOCK_M + tl.arange(0, BLOCK_M)
    key_positions = tl.arange(0, BLOCK_N)
    qk_channels = tl.arange(0, BLOCK_QK)
    value_channels = tl.arange(0, BLOCK_V)
    valid_queries = query_positions < SEQ_LEN

    q_offsets = (
        ((batch * SEQ_LEN + query_positions[:, None]) * NUM_HEADS + head) * QK_DIM
        + qk_channels[None, :]
    )
    value_offsets = (
        ((batch * SEQ_LEN + query_positions[:, None]) * NUM_HEADS + head) * V_DIM
        + value_channels[None, :]
    )
    lse_offsets = (batch * NUM_HEADS + head) * SEQ_LEN + query_positions

    q = tl.load(
        Q + q_offsets,
        mask=valid_queries[:, None] & (qk_channels[None, :] < QK_DIM),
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

    grad_q = tl.zeros((BLOCK_M, BLOCK_QK), tl.float32)

    # Causal early exit: keys beyond the last query of this block are fully masked, so
    # skipping them is exact. Out-of-range keys inside the last block stay masked below.
    key_end = (query_block + 1) * BLOCK_M
    for key_start in range(0, key_end, BLOCK_N):
        current_keys = key_start + key_positions
        k_offsets = (
            ((batch * SEQ_LEN + current_keys[:, None]) * NUM_HEADS + head) * QK_DIM
            + qk_channels[None, :]
        )
        v_offsets = (
            ((batch * SEQ_LEN + current_keys[:, None]) * NUM_HEADS + head) * V_DIM
            + value_channels[None, :]
        )
        k = tl.load(
            K + k_offsets,
            mask=(current_keys[:, None] < SEQ_LEN)
            & (qk_channels[None, :] < QK_DIM),
            other=0.0,
        ).to(tl.float32)
        v = tl.load(
            V + v_offsets,
            mask=(current_keys[:, None] < SEQ_LEN)
            & (value_channels[None, :] < V_DIM),
            other=0.0,
        ).to(tl.float32)

        scores = tl.dot(q, tl.trans(k)) * SOFTMAX_SCALE
        causal_mask = (
            valid_queries[:, None]
            & (current_keys[None, :] < SEQ_LEN)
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
        grad_q += tl.dot(grad_scores, k) * SOFTMAX_SCALE

    tl.store(
        DQ + q_offsets,
        grad_q,
        mask=valid_queries[:, None] & (qk_channels[None, :] < QK_DIM),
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
    BLOCK_QK: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    key_block = tl.program_id(0)
    head = tl.program_id(1)
    batch = tl.program_id(2)

    key_positions = key_block * BLOCK_N + tl.arange(0, BLOCK_N)
    query_positions = tl.arange(0, BLOCK_M)
    qk_channels = tl.arange(0, BLOCK_QK)
    value_channels = tl.arange(0, BLOCK_V)
    valid_keys = key_positions < SEQ_LEN

    k_offsets = (
        ((batch * SEQ_LEN + key_positions[:, None]) * NUM_HEADS + head) * QK_DIM
        + qk_channels[None, :]
    )
    v_offsets = (
        ((batch * SEQ_LEN + key_positions[:, None]) * NUM_HEADS + head) * V_DIM
        + value_channels[None, :]
    )
    k = tl.load(
        K + k_offsets,
        mask=valid_keys[:, None] & (qk_channels[None, :] < QK_DIM),
        other=0.0,
    ).to(tl.float32)
    v = tl.load(
        V + v_offsets,
        mask=valid_keys[:, None] & (value_channels[None, :] < V_DIM),
        other=0.0,
    ).to(tl.float32)

    grad_k = tl.zeros((BLOCK_N, BLOCK_QK), tl.float32)
    grad_v = tl.zeros((BLOCK_N, BLOCK_V), tl.float32)

    # Causal early exit: queries before the first key of this block see none of its keys.
    query_begin = (key_block * BLOCK_N) // BLOCK_M * BLOCK_M
    for query_start in range(query_begin, SEQ_LEN, BLOCK_M):
        current_queries = query_start + query_positions
        valid_queries = current_queries < SEQ_LEN
        q_offsets = (
            ((batch * SEQ_LEN + current_queries[:, None]) * NUM_HEADS + head) * QK_DIM
            + qk_channels[None, :]
        )
        query_value_offsets = (
            ((batch * SEQ_LEN + current_queries[:, None]) * NUM_HEADS + head) * V_DIM
            + value_channels[None, :]
        )
        lse_offsets = (batch * NUM_HEADS + head) * SEQ_LEN + current_queries

        q = tl.load(
            Q + q_offsets,
            mask=valid_queries[:, None] & (qk_channels[None, :] < QK_DIM),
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

        scores = tl.dot(q, tl.trans(k)) * SOFTMAX_SCALE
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
        grad_k += tl.dot(tl.trans(grad_scores), q) * SOFTMAX_SCALE
        grad_v += tl.dot(tl.trans(probabilities), grad_output)

    tl.store(
        DK + k_offsets,
        grad_k,
        mask=valid_keys[:, None] & (qk_channels[None, :] < QK_DIM),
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

        block_m = 16
        block_n = 32
        block_qk = 256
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
            block_qk,
            block_v,
            num_warps=4,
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

        block_m = 16
        block_n = 32
        block_qk = 256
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
            block_qk,
            block_v,
            num_warps=4,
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
            block_qk,
            block_v,
            num_warps=4,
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
