"""Chunkwise PyTorch replacement for Raon's token-serial RDA recurrence.

This is the matmul-based implementation supplied for local Raon testing. It
uses ordinary PyTorch operations and does not require Triton or a custom build.
"""

import math

import torch
import torch.nn.functional as F


def chunk_rda(q, k, v, log_alpha, beta, state, chunk=16):
    """Drop-in for torch_recurrent_rda with [B, T, H, D] input layout."""
    if not isinstance(chunk, int) or isinstance(chunk, bool) or chunk < 1:
        raise ValueError(f"chunk must be a positive integer; got {chunk!r}")

    B, T, H, K = k.shape
    V = v.shape[-1]
    dev = q.device
    out_dtype = v.dtype
    C = chunk
    pad = (-T) % C

    qf, kf, vf = q.float(), k.float(), v.float()
    la, bf = log_alpha.float(), beta.float()
    if pad:
        qf = F.pad(qf, (0, 0, 0, 0, 0, pad))
        kf = F.pad(kf, (0, 0, 0, 0, 0, pad))
        vf = F.pad(vf, (0, 0, 0, 0, 0, pad))
        la = F.pad(la, (0, 0, 0, 0, 0, pad))
        bf = F.pad(bf, (0, 0, 0, pad))
    N = (T + pad) // C

    def to_chunks(x):
        return x.reshape(B, N, C, H, x.shape[-1]).permute(0, 3, 1, 2, 4)

    q_, k_, v_, la_ = to_chunks(qf), to_chunks(kf), to_chunks(vf), to_chunks(la)
    b_ = bf.reshape(B, N, C, H).permute(0, 3, 1, 2)

    g = la_.cumsum(-2)
    gamma = g.exp()
    g_last = g[..., -1:, :]

    pair = (g.unsqueeze(-2) - g.unsqueeze(-3)).clamp(max=0.0).exp()
    w = pair * k_.unsqueeze(-3)
    kk = (w * k_.unsqueeze(-2)).sum(-1)
    qk = (w * q_.unsqueeze(-2)).sum(-1)
    del pair, w

    strict = torch.ones(C, C, dtype=torch.bool, device=dev).tril(-1)
    incl = torch.ones(C, C, dtype=torch.bool, device=dev).tril()
    eye = torch.eye(C, dtype=torch.float32, device=dev)
    a_mat = kk * b_.unsqueeze(-2) * strict
    qk = qk * incl

    # (I + A)^-1 = sum_j (-A)^j because A is strictly lower triangular.
    m = -a_mat
    inv = eye + m
    p = m
    for _ in range(max(0, math.ceil(math.log2(C)) - 1)):
        p = p @ p
        inv = inv @ (eye + p)

    k_gamma = k_ * gamma
    q_gamma = q_ * gamma
    k_dec = k_ * (g_last - g).exp()
    gamma_last = gamma[..., -1, :]

    s_state = (
        torch.zeros(B, H, V, K, dtype=torch.float32, device=dev)
        if state is None
        else state.float()
    )
    # unbind once instead of indexing [:, :, n] per chunk: the backward of N separate
    # selects allocates a full zero tensor and an add_ per chunk (O(N^2) traffic),
    # whereas unbind's backward is a single stack.
    v_u, kg_u, inv_u, b_u, qg_u, qk_u, gl_u, kd_u = (
        t.unbind(2) for t in (v_, k_gamma, inv, b_, q_gamma, qk, gamma_last, k_dec)
    )
    outs = []
    for n in range(N):
        s_t = s_state.transpose(-1, -2)
        r = v_u[n] - kg_u[n] @ s_t
        err = inv_u[n] @ r
        b_err = err * b_u[n].unsqueeze(-1)
        outs.append(qg_u[n] @ s_t + qk_u[n] @ b_err)
        s_state = (
            s_state * gl_u[n].unsqueeze(-2)
            + b_err.transpose(-1, -2) @ kd_u[n]
        )

    out = torch.stack(outs, dim=2)
    out = out.permute(0, 2, 3, 1, 4).reshape(B, N * C, H, V)[:, :T]
    return out.to(out_dtype), s_state


def _contiguous_grad(grad):
    return None if grad.is_contiguous() else grad.contiguous()


def contiguous_grad_forward_hook(module, args, output):
    """Forward hook: make the gradient arriving at ``output`` contiguous.

    The RDA short convolution returns ``x.transpose(1, 2)``, so the gradient that
    reaches q_proj/k_proj/v_proj is a transposed view. The backward GEMM
    ``grad @ W`` then runs with a transposed left operand, for which rocBLAS on
    gfx900 picks a ~20x slower kernel (MT64x1x64). A contiguous gradient avoids it.
    """
    if isinstance(output, torch.Tensor) and output.requires_grad:
        output.register_hook(_contiguous_grad)
    return None
