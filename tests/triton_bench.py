#!/usr/bin/env python3
"""Triton performance benchmark for GFX900 (Vega10: MI25 / WX 9100 / Vega 64).

Every benchmark case runs in its own subprocess, so an LLVM "Cannot select"
abort or a hang in one kernel is reported as CRASH/TIMEOUT instead of killing
the whole run.  Each case checks the Triton result against a PyTorch reference
and compares speed against the PyTorch (rocBLAS / ATen) equivalent.

Usage:
    python triton_bench.py                  # everything
    python triton_bench.py --quick          # smaller sizes
    python triton_bench.py --only matmul    # substring filter (comma separated)
    python triton_bench.py --list
    python triton_bench.py --json out.json

Columns:  ratio = torch_ms / triton_ms   (>1.0 means Triton is faster)
          %peak = achieved / theoretical peak (bandwidth or FLOPs)
"""

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

# Approximate theoretical peaks of a Vega10 (WX 9100 / MI25, 64 CU @ ~1.5 GHz).
DEFAULT_PEAKS = {"bw": 484.0, "fp32": 12.3, "fp16": 24.6}  # GB/s, TFLOPs, TFLOPs


# --------------------------------------------------------------------------- #
# Kernels
# --------------------------------------------------------------------------- #
@triton.jit
def k_add(x, y, o, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(o + offs, tl.load(x + offs, mask=m) + tl.load(y + offs, mask=m), mask=m)


@triton.jit
def k_rowsum(x, o, N, stride, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    acc = tl.zeros([BLOCK], tl.float32)
    for off in range(0, N, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        acc += tl.load(x + row * stride + cols, mask=cols < N, other=0.0).to(tl.float32)
    tl.store(o + row, tl.sum(acc, 0))


@triton.jit
def k_softmax(x, o, N, stride, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    m = cols < N
    v = tl.load(x + row * stride + cols, mask=m, other=-float("inf")).to(tl.float32)
    v = v - tl.max(v, 0)
    e = tl.exp(v)
    s = tl.sum(e, 0)
    tl.store(o + row * stride + cols, (e / s).to(o.dtype.element_ty), mask=m)


@triton.jit
def k_layernorm(x, w, b, o, N, stride, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    m = cols < N
    v = tl.load(x + row * stride + cols, mask=m, other=0.0).to(tl.float32)
    mean = tl.sum(v, 0) / N
    d = tl.where(m, v - mean, 0.0)
    var = tl.sum(d * d, 0) / N
    r = 1.0 / tl.sqrt(var + eps)
    wv = tl.load(w + cols, mask=m, other=1.0).to(tl.float32)
    bv = tl.load(b + cols, mask=m, other=0.0).to(tl.float32)
    tl.store(o + row * stride + cols, (d * r * wv + bv).to(o.dtype.element_ty), mask=m)


@triton.jit
def k_rmsnorm(x, w, o, N, stride, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    m = cols < N
    v = tl.load(x + row * stride + cols, mask=m, other=0.0).to(tl.float32)
    r = 1.0 / tl.sqrt(tl.sum(v * v, 0) / N + eps)
    wv = tl.load(w + cols, mask=m, other=1.0).to(tl.float32)
    tl.store(o + row * stride + cols, (v * r * wv).to(o.dtype.element_ty), mask=m)


@triton.jit
def k_swiglu(a, b, o, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    av = tl.load(a + offs, mask=m).to(tl.float32)
    bv = tl.load(b + offs, mask=m).to(tl.float32)
    tl.store(o + offs, (av * tl.sigmoid(av) * bv).to(o.dtype.element_ty), mask=m)


@triton.jit
def k_crossentropy(logits, tgt, loss, V, stride, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    mx = tl.full([BLOCK], -float("inf"), tl.float32)
    for off in range(0, V, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        v = tl.load(logits + row * stride + cols, mask=cols < V, other=-float("inf")).to(tl.float32)
        mx = tl.maximum(mx, v)
    mxs = tl.max(mx, 0)
    acc = tl.zeros([BLOCK], tl.float32)
    for off in range(0, V, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        v = tl.load(logits + row * stride + cols, mask=cols < V, other=-float("inf")).to(tl.float32)
        acc += tl.exp(v - mxs)
    lse = tl.log(tl.sum(acc, 0)) + mxs
    t = tl.load(tgt + row)
    tl.store(loss + row, lse - tl.load(logits + row * stride + t).to(tl.float32))


@triton.jit
def k_cumsum(x, o, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    v = tl.load(x + row * N + cols, mask=cols < N, other=0.0)
    tl.store(o + row * N + cols, tl.cumsum(v, 0), mask=cols < N)


@triton.jit
def k_transpose(x, o, M, N, BM: tl.constexpr, BN: tl.constexpr):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    t = tl.load(x + rm[:, None] * N + rn[None, :], mask=(rm[:, None] < M) & (rn[None, :] < N))
    tl.store(o + rn[:, None] * M + rm[None, :], tl.trans(t), mask=(rn[:, None] < N) & (rm[None, :] < M))


@triton.jit
def k_hist(idx, out, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    i = tl.load(idx + offs, mask=m, other=0)
    tl.atomic_add(out + i, tl.full([BLOCK], 1.0, tl.float32), mask=m)


@triton.jit
def k_embed(table, idx, out, D, BLOCK: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    r = tl.load(idx + t).to(tl.int64)
    for off in range(0, D, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        m = cols < D
        v = tl.load(table + r * D + cols, mask=m)
        tl.store(out + t * D + cols, v, mask=m)


@triton.jit
def k_dequant4(packed, scales, out, n_pairs, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    p = tl.load(packed + offs, mask=offs < n_pairs, other=0).to(tl.int32)
    lo = (p & 0xF).to(tl.float32) - 8.0
    hi = ((p >> 4) & 0xF).to(tl.float32) - 8.0
    vals = tl.interleave(lo, hi)  # [2*BLOCK]
    eo = pid * (2 * BLOCK) + tl.arange(0, 2 * BLOCK)
    m = eo < 2 * n_pairs
    s = tl.load(scales + eo // 64, mask=m, other=0.0).to(tl.float32)
    tl.store(out + eo, (vals * s).to(tl.float16), mask=m)


@triton.jit
def k_adamw(p, g, m, v, n, lr, b1, b2, eps, wd, bc1, bc2, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    k = offs < n
    pv = tl.load(p + offs, mask=k)
    gv = tl.load(g + offs, mask=k)
    mv = tl.load(m + offs, mask=k)
    vv = tl.load(v + offs, mask=k)
    pv = pv * (1.0 - lr * wd)
    mv = b1 * mv + (1.0 - b1) * gv
    vv = b2 * vv + (1.0 - b2) * gv * gv
    pv = pv - lr * (mv / bc1) / (tl.sqrt(vv / bc2) + eps)
    tl.store(p + offs, pv, mask=k)
    tl.store(m + offs, mv, mask=k)
    tl.store(v + offs, vv, mask=k)


def _mm_configs():
    cfgs = [
        (128, 128, 32, 8),
        (128, 64, 32, 4),
        (64, 128, 32, 4),
        (64, 64, 32, 4),
        (128, 128, 16, 4),
        (64, 64, 64, 4),
        (32, 128, 64, 4),
        (16, 128, 64, 4),
        (16, 64, 128, 4),
    ]
    return [
        triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk, "GROUP_M": 8}, num_warps=w, num_stages=2)
        for bm, bn, bk, w in cfgs
    ]


@triton.autotune(configs=_mm_configs(), key=["M", "N", "K"])
@triton.jit
def k_matmul(a_ptr, b_ptr, c_ptr, M, N, K, sam, sak, sbk, sbn, scm, scn,
             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
             GROUP_M: tl.constexpr, ACC_INT: tl.constexpr):
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BLOCK_M)
    num_n = tl.cdiv(N, BLOCK_N)
    group = GROUP_M * num_n
    gid = pid // group
    first_m = gid * GROUP_M
    gsize = min(num_m - first_m, GROUP_M)
    pid_m = first_m + (pid % group) % gsize
    pid_n = (pid % group) // gsize

    offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + offs_m[:, None] * sam + offs_k[None, :] * sak
    b_ptrs = b_ptr + offs_k[:, None] * sbk + offs_n[None, :] * sbn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32 if ACC_INT else tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        rem = K - k * BLOCK_K
        a = tl.load(a_ptrs, mask=offs_k[None, :] < rem, other=0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < rem, other=0)
        acc = tl.dot(a, b, acc, input_precision="ieee")
        a_ptrs += BLOCK_K * sak
        b_ptrs += BLOCK_K * sbk

    c = acc.to(c_ptr.dtype.element_ty)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    tl.store(c_ptr + rm[:, None] * scm + rn[None, :] * scn, c,
             mask=(rm[:, None] < M) & (rn[None, :] < N))


@triton.jit
def k_attn_fwd(Q, K, V, O, sm_scale,
               s_h, s_m, N_CTX,
               BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_D: tl.constexpr,
               CAUSAL: tl.constexpr):
    start_m = tl.program_id(0)
    off_h = tl.program_id(1).to(tl.int64)
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_D)
    base = off_h * s_h
    q = tl.load(Q + base + offs_m[:, None] * s_m + offs_d[None, :])
    m_i = tl.full([BLOCK_M], -float("inf"), tl.float32)
    l_i = tl.full([BLOCK_M], 1.0, tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_D], tl.float32)
    qk_scale = sm_scale * 1.44269504
    hi = (start_m + 1) * BLOCK_M if CAUSAL else N_CTX
    for start_n in range(0, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        k = tl.load(K + base + offs_n[None, :] * s_m + offs_d[:, None])  # [D, N]
        qk = tl.dot(q, k) * qk_scale
        if CAUSAL:
            qk = tl.where(offs_m[:, None] >= offs_n[None, :], qk, -float("inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.exp2(qk - m_ij[:, None])
        alpha = tl.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(V + base + offs_n[:, None] * s_m + offs_d[None, :])
        acc = tl.dot(p.to(v.dtype), v, acc)
        m_i = m_ij
    acc = acc / l_i[:, None]
    tl.store(O + base + offs_m[:, None] * s_m + offs_d[None, :], acc.to(O.dtype.element_ty))


# --------------------------------------------------------------------------- #
# Harness helpers
# --------------------------------------------------------------------------- #
DEV = "cuda"
QUICK = False


def sync():
    torch.cuda.synchronize()


def timeit(fn, min_iters=5, max_iters=200, target_ms=400.0):
    """Median runtime in ms using device events; iteration count adapts to cost."""
    fn()
    fn()
    sync()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    fn()
    e.record()
    sync()
    t0 = max(s.elapsed_time(e), 1e-3)
    iters = int(min(max(target_ms / t0, min_iters), max_iters))
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        fn()
        ends[i].record()
    sync()
    ts = sorted(a.elapsed_time(b) for a, b in zip(starts, ends))
    return ts[len(ts) // 2]


def first_call(fn):
    """Seconds for the first call (JIT compile + autotune)."""
    sync()
    t = time.perf_counter()
    fn()
    sync()
    return time.perf_counter() - t


def nerr(x, ref):
    x, ref = x.float(), ref.float()
    return ((x - ref).abs().max() / (ref.abs().max() + 1e-6)).item()


def row(bench, cfg, tri_ms, ref_ms, work, kind, peak, err, tol, first_s=None, note=""):
    r = {
        "bench": bench, "cfg": cfg, "tri_ms": tri_ms, "ref_ms": ref_ms,
        "kind": kind, "peak": peak, "err": err, "tol": tol,
        "first_s": first_s, "note": note, "status": "OK",
    }
    if work:
        scale = 1e6 if kind == "bw" else 1e9
        r["tri_rate"] = work / tri_ms / scale
        r["ref_rate"] = work / ref_ms / scale if ref_ms else None
    if err is not None and not (err <= tol):
        r["status"] = "WRONG"
    return r


def run_pair(bench, cfg, tri_fn, ref_fn, check, work, kind, peak, tol, note=""):
    """Compile+check Triton, then time both.  tri_fn/ref_fn return the output tensor."""
    first_s = first_call(tri_fn)
    err = nerr(tri_fn(), check()) if check is not None else None
    tri_ms = timeit(tri_fn)
    ref_ms = None
    if ref_fn is not None:
        try:
            ref_ms = timeit(ref_fn)
        except Exception as ex:  # torch path unsupported on this build
            note = (note + " torch:" + type(ex).__name__).strip()
    return row(bench, cfg, tri_ms, ref_ms, work, kind, peak, err, tol, first_s, note)


def pow2(n):
    return 1 << (n - 1).bit_length()


def warps_for(block):
    return 4 if block <= 2048 else 8 if block <= 8192 else 16


CASES = {}


def case(name):
    def deco(fn):
        CASES[name] = fn
        return fn
    return deco


def S(full, quick):
    return quick if QUICK else full


# --------------------------------------------------------------------------- #
# Cases
# --------------------------------------------------------------------------- #
@case("launch_overhead")
def _():
    x = torch.empty(1024, device=DEV)
    o = torch.empty_like(x)
    n = 1024
    k = lambda: k_add[(1,)](x, x, o, n, BLOCK=1024)
    t = lambda: torch.add(x, x, out=o)
    out = []
    first_s = first_call(k)
    res = {}
    for name, f in (("triton", k), ("torch", t)):
        f(); sync()
        t0 = time.perf_counter()
        for _ in range(500):
            f()
        sync()
        res[name] = (time.perf_counter() - t0) / 500 * 1e3
    out.append(row("launch_overhead", "1 tiny kernel", res["triton"], res["torch"], 0, "bw", "bw", None, 0, first_s,
                   "ms per launch (CPU-side, includes Python)"))
    return out


@case("vecadd")
def _():
    out = []
    n = S(2 ** 25, 2 ** 22)
    for dt in (torch.float32, torch.float16):
        x = torch.randn(n, device=DEV).to(dt)
        y = torch.randn(n, device=DEV).to(dt)
        o = torch.empty_like(x)
        tri = lambda: (k_add[(triton.cdiv(n, 1024),)](x, y, o, n, BLOCK=1024), o)[1]
        ref = lambda: torch.add(x, y)
        out.append(run_pair("vecadd", f"{str(dt)[6:]} n=2^{int(math.log2(n))}", tri, ref, lambda: x + y,
                            3 * n * x.element_size(), "bw", "bw", 1e-6))
    return out


@case("rowsum")
def _():
    M, N = S(8192, 2048), 4096
    x = torch.randn(M, N, device=DEV)
    o = torch.empty(M, device=DEV)
    B = 1024
    tri = lambda: (k_rowsum[(M,)](x, o, N, x.stride(0), BLOCK=B, num_warps=4), o)[1]
    return [run_pair("rowsum", f"fp32 {M}x{N}", tri, lambda: x.sum(1), lambda: x.sum(1), M * N * 4, "bw", "bw", 1e-4)]


@case("softmax")
def _():
    out = []
    for dt in (torch.float32, torch.float16):
        for M, N in S([(4096, 1024), (4096, 4096), (1024, 16384)], [(2048, 1024), (2048, 4096)]):
            x = torch.randn(M, N, device=DEV).to(dt)
            o = torch.empty_like(x)
            B = pow2(N)
            tri = lambda: (k_softmax[(M,)](x, o, N, x.stride(0), BLOCK=B, num_warps=warps_for(B)), o)[1]
            ref = lambda: torch.softmax(x, dim=-1)
            out.append(run_pair("softmax", f"{str(dt)[6:]} {M}x{N}", tri, ref, ref,
                                2 * M * N * x.element_size(), "bw", "bw", 2e-2 if dt == torch.float16 else 1e-4))
    return out


@case("layernorm")
def _():
    out = []
    for dt in (torch.float32, torch.float16):
        for M, N in S([(4096, 4096), (8192, 1024)], [(2048, 4096)]):
            x = torch.randn(M, N, device=DEV).to(dt)
            w = torch.randn(N, device=DEV).to(dt)
            b = torch.randn(N, device=DEV).to(dt)
            o = torch.empty_like(x)
            B = pow2(N)
            tri = lambda: (k_layernorm[(M,)](x, w, b, o, N, x.stride(0), 1e-5, BLOCK=B, num_warps=warps_for(B)), o)[1]
            ref = lambda: F.layer_norm(x, (N,), w, b, 1e-5)
            out.append(run_pair("layernorm", f"{str(dt)[6:]} {M}x{N}", tri, ref, ref,
                                2 * M * N * x.element_size(), "bw", "bw", 2e-2 if dt == torch.float16 else 1e-4))
    return out


@case("rmsnorm")
def _():
    out = []
    for dt in (torch.float32, torch.float16):
        for M, N in S([(4096, 4096), (8192, 2048)], [(2048, 4096)]):
            x = torch.randn(M, N, device=DEV).to(dt)
            w = torch.randn(N, device=DEV).to(dt)
            o = torch.empty_like(x)
            B = pow2(N)
            tri = lambda: (k_rmsnorm[(M,)](x, w, o, N, x.stride(0), 1e-6, BLOCK=B, num_warps=warps_for(B)), o)[1]
            ref = lambda: F.rms_norm(x, (N,), w, 1e-6)
            out.append(run_pair("rmsnorm", f"{str(dt)[6:]} {M}x{N}", tri, ref, ref,
                                2 * M * N * x.element_size(), "bw", "bw", 2e-2 if dt == torch.float16 else 1e-4))
    return out


@case("swiglu")
def _():
    M, N = S(4096, 2048), 11008
    out = []
    for dt in (torch.float32, torch.float16):
        a = torch.randn(M, N, device=DEV).to(dt)
        b = torch.randn(M, N, device=DEV).to(dt)
        o = torch.empty_like(a)
        n = a.numel()
        tri = lambda: (k_swiglu[(triton.cdiv(n, 1024),)](a, b, o, n, BLOCK=1024), o)[1]
        ref = lambda: F.silu(a) * b
        out.append(run_pair("swiglu", f"{str(dt)[6:]} {M}x{N} (fused vs eager)", tri, ref, ref,
                            3 * n * a.element_size(), "bw", "bw", 2e-2 if dt == torch.float16 else 1e-4))
    return out


@case("crossentropy")
def _():
    M, V = S(4096, 1024), 32000
    x = torch.randn(M, V, device=DEV) * 3
    t = torch.randint(0, V, (M,), device=DEV)
    o = torch.empty(M, device=DEV)
    tri = lambda: (k_crossentropy[(M,)](x, t, o, V, x.stride(0), BLOCK=2048, num_warps=8), o)[1]
    ref = lambda: F.cross_entropy(x, t, reduction="none")
    return [run_pair("crossentropy", f"fp32 {M}x{V}", tri, ref, ref, M * V * 4, "bw", "bw", 1e-4,
                     note="rate counts one read of logits")]


@case("cumsum")
def _():
    M, N = S(8192, 2048), 2048
    x = torch.randn(M, N, device=DEV)
    o = torch.empty_like(x)
    tri = lambda: (k_cumsum[(M,)](x, o, N, BLOCK=2048, num_warps=8), o)[1]
    ref = lambda: torch.cumsum(x, 1)
    return [run_pair("cumsum", f"fp32 {M}x{N}", tri, ref, ref, 2 * M * N * 4, "bw", "bw", 1e-3)]


@case("transpose")
def _():
    M, N = S(8192, 2048), 4096
    x = torch.randn(M, N, device=DEV)
    o = torch.empty(N, M, device=DEV)
    grid = (triton.cdiv(M, 64), triton.cdiv(N, 64))
    tri = lambda: (k_transpose[grid](x, o, M, N, BM=64, BN=64, num_warps=4), o)[1]
    ref = lambda: x.t().contiguous()
    return [run_pair("transpose", f"fp32 {M}x{N}", tri, ref, ref, 2 * M * N * 4, "bw", "bw", 0.0)]


@case("atomic_hist")
def _():
    n, bins = S(2 ** 24, 2 ** 21), 1024
    idx = torch.randint(0, bins, (n,), device=DEV, dtype=torch.int32)
    ones = torch.ones(n, device=DEV)
    out = torch.zeros(bins, device=DEV)

    def tri():
        out.zero_()
        k_hist[(triton.cdiv(n, 1024),)](idx, out, n, BLOCK=1024)
        return out

    def ref():
        r = torch.zeros(bins, device=DEV)
        r.index_add_(0, idx, ones)
        return r

    return [run_pair("atomic_hist", f"fp32 atomics n={n} bins={bins}", tri, ref, ref, 4 * n, "bw", "bw", 0.0)]


@case("embedding")
def _():
    V, D, T = 32000, 4096, S(32768, 8192)
    table = torch.randn(V, D, device=DEV).half()
    idx = torch.randint(0, V, (T,), device=DEV)
    o = torch.empty(T, D, device=DEV, dtype=torch.float16)
    tri = lambda: (k_embed[(T,)](table, idx, o, D, BLOCK=1024, num_warps=4), o)[1]
    ref = lambda: F.embedding(idx, table)
    return [run_pair("embedding", f"fp16 gather {T}x{D}", tri, ref, ref, 2 * T * D * 2, "bw", "bw", 0.0)]


@case("dequant4bit")
def _():
    n = S(2 ** 26, 2 ** 22)
    packed = torch.randint(0, 256, (n // 2,), device=DEV, dtype=torch.uint8)
    scales = (torch.rand(n // 64, device=DEV) + 0.5).half()
    o = torch.empty(n, device=DEV, dtype=torch.float16)
    BLOCK = 1024
    tri = lambda: (k_dequant4[(triton.cdiv(n // 2, BLOCK),)](packed, scales, o, n // 2, BLOCK=BLOCK, num_warps=4), o)[1]

    def ref():
        lo = (packed & 0xF).float() - 8.0
        hi = (packed >> 4).float() - 8.0
        v = torch.stack([lo, hi], dim=-1).reshape(-1, 64)
        return (v * scales.float()[:, None]).reshape(-1).half()

    return [run_pair("dequant4bit", f"4bit->fp16 n=2^{int(math.log2(n))} (QLoRA-style)", tri, ref, ref,
                     int(n * 0.5 + n * 2 + n // 64 * 2), "bw", "bw", 1e-3, note="torch = eager ops")]


@case("adamw")
def _():
    n = S(2 ** 25, 2 ** 21)
    p0, g = torch.randn(n, device=DEV), torch.randn(n, device=DEV)
    lr, b1, b2, eps, wd, step = 1e-3, 0.9, 0.999, 1e-8, 0.01, 10
    bc1, bc2 = 1 - b1 ** step, 1 - b2 ** step
    p, m, v = p0.clone(), torch.zeros(n, device=DEV), torch.zeros(n, device=DEV)

    def tri():
        k_adamw[(triton.cdiv(n, 1024),)](p, g, m, v, n, lr, b1, b2, eps, wd, bc1, bc2, BLOCK=1024)
        return p

    def ref_state():
        rp, rm, rv = p0.clone(), torch.zeros(n, device=DEV), torch.zeros(n, device=DEV)
        rp.mul_(1 - lr * wd)
        rm.mul_(b1).add_(g, alpha=1 - b1)
        rv.mul_(b2).addcmul_(g, g, value=1 - b2)
        rp.addcdiv_(rm / bc1, (rv / bc2).sqrt_().add_(eps), value=-lr)
        return rp

    # correctness on a fresh single step
    p.copy_(p0); m.zero_(); v.zero_()
    first_s = first_call(tri)
    p.copy_(p0); m.zero_(); v.zero_()
    err = nerr(tri(), ref_state())
    tri_ms = timeit(tri)
    ref_ms = timeit(ref_state)
    return [row("adamw", f"fp32 n=2^{int(math.log2(n))}", tri_ms, ref_ms, 7 * 4 * n, "bw", "bw", err, 1e-4,
                first_s, "torch = eager ops")]


def tri_matmul(a, b):
    M, K = a.shape
    N = b.shape[1]
    c = torch.empty((M, N), device=a.device, dtype=torch.int32 if a.dtype == torch.int8 else a.dtype)
    grid = lambda META: (triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),)
    k_matmul[grid](a, b, c, M, N, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                   c.stride(0), c.stride(1), ACC_INT=(a.dtype == torch.int8))
    return c


def _matmul_case(name, dt, shapes, peak, tol):
    out = []
    for M, N, K in shapes:
        if dt == torch.int8:
            a = torch.randint(-8, 8, (M, K), device=DEV, dtype=torch.int8)
            b = torch.randint(-8, 8, (K, N), device=DEV, dtype=torch.int8)
            check = lambda: (a.float() @ b.float()).int()
            ref = lambda: torch._int_mm(a, b)
        else:
            a = torch.randn(M, K, device=DEV).to(dt)
            b = torch.randn(K, N, device=DEV).to(dt)
            check = lambda: (a.float() @ b.float())
            ref = lambda: a @ b
        tri = lambda: tri_matmul(a, b)
        # int8: torch._int_mm may be missing on ROCm -> run_pair then omits the torch time.
        out.append(run_pair(name, f"{M}x{N}x{K}", tri, ref, check, 2 * M * N * K, "flops", peak, tol))
    return out


@case("matmul_fp32")
def _():
    return _matmul_case("matmul_fp32", torch.float32, S([(2048,) * 3, (4096,) * 3], [(1024,) * 3]), "fp32", 1e-4)


@case("matmul_fp16")
def _():
    shapes = S([(2048,) * 3, (4096,) * 3, (4096, 11008, 4096), (16, 4096, 4096)], [(1024,) * 3, (16, 4096, 4096)])
    return _matmul_case("matmul_fp16", torch.float16, shapes, "fp16", 2e-2)


@case("matmul_bf16")
def _():
    return _matmul_case("matmul_bf16", torch.bfloat16, S([(2048,) * 3, (4096,) * 3], [(1024,) * 3]), "fp32", 3e-2)


@case("matmul_int8")
def _():
    return _matmul_case("matmul_int8", torch.int8, S([(2048,) * 3, (4096,) * 3], [(1024,) * 3]), "fp32", 0.0)


@case("attention_fp16")
def _():
    B, H, D = 2, 8, 64
    N = S(2048, 512)
    q, k, v = (torch.randn(B * H, N, D, device=DEV).half() for _ in range(3))
    o = torch.empty_like(q)
    scale = D ** -0.5
    q4, k4, v4 = (t.view(B, H, N, D) for t in (q, k, v))
    out = []
    for causal in (False, True):
        def make(bm):
            def f():
                k_attn_fwd[(triton.cdiv(N, bm), B * H)](q, k, v, o, scale, N * D, D, N,
                                                        BLOCK_M=bm, BLOCK_N=bm, HEAD_D=D, CAUSAL=causal, num_warps=4)
                return o
            return f

        def check():
            s = (q.float() @ k.float().transpose(-1, -2)) * scale
            if causal:
                s = s.masked_fill(~torch.ones(N, N, dtype=torch.bool, device=DEV).tril(), float("-inf"))
            return s.softmax(-1) @ v.float()

        flops = 4 * B * H * N * N * D * (0.5 if causal else 1.0)
        best = None
        for bm in (32, 64):
            try:
                f = make(bm)
                first_s = first_call(f)
                ms = timeit(f)
                if best is None or ms < best[0]:
                    best = (ms, bm, f, first_s)
            except Exception as ex:
                print(f"    attention BLOCK={bm} failed: {type(ex).__name__}: {str(ex).splitlines()[0][:100]}",
                      file=sys.stderr)
        if best is None:
            raise RuntimeError("all attention configs failed")
        ms, bm, f, first_s = best
        err = nerr(f(), check())
        ref_ms, note = None, ""
        try:
            ref_ms = timeit(lambda: F.scaled_dot_product_attention(q4, k4, v4, is_causal=causal))
        except Exception as ex:
            note = "torch sdpa:" + type(ex).__name__
        out.append(row("attention_fp16", f"B{B} H{H} N{N} D{D} {'causal' if causal else 'full'} blk={bm}",
                       ms, ref_ms, flops, "flops", "fp16", err, 2e-2, first_s, note))
    return out


# --------------------------------------------------------------------------- #
# Child / parent plumbing
# --------------------------------------------------------------------------- #
def run_child(args):
    global QUICK
    QUICK = args.quick
    torch.manual_seed(0)
    rows = CASES[args.child]()
    with open(args.out, "w") as fh:
        json.dump(rows, fh)


def fmt(x, spec):
    return "-" if x is None else format(x, spec)


def finalize(r, peaks):
    peak = peaks.get(r.get("peak"))
    r["pct_peak"] = (r["tri_rate"] / peak * 100.0) if r.get("tri_rate") and peak else None
    r["ratio"] = (r["ref_ms"] / r["tri_ms"]) if r.get("ref_ms") and r.get("tri_ms") else None
    return r


def print_table(rows):
    hdr = f"{'benchmark':<16} {'config':<46} {'tri ms':>9} {'torch ms':>9} {'tri rate':>10} {'%peak':>6} {'ratio':>6} {'err':>9}  status"
    print("\n" + hdr)
    print("-" * len(hdr))
    for r in rows:
        unit = "GB/s" if r.get("kind") == "bw" else "TF"
        rate = fmt(r.get("tri_rate"), ".1f" if unit == "GB/s" else ".2f")
        print(f"{r['bench']:<16} {r['cfg'][:46]:<46} {fmt(r.get('tri_ms'), '.3f'):>9} {fmt(r.get('ref_ms'), '.3f'):>9} "
              f"{rate:>7} {unit:<3} {fmt(r.get('pct_peak'), '.0f'):>5}% {fmt(r.get('ratio'), '.2f'):>6} "
              f"{fmt(r.get('err'), '.1e'):>9}  {r['status']}" + (f"  [{r['note']}]" if r.get("note") else ""))


def verdict(ratio):
    return "good" if ratio >= 0.8 else "ok" if ratio >= 0.5 else "slow"


def print_summary(rows):
    good = [r for r in rows if r["status"] in ("OK", "WRONG") and r.get("ratio")]
    bad = [r for r in rows if r["status"] not in ("OK",)]
    print("\n=== Summary ===")
    for kind, label in (("bw", "memory-bound"), ("flops", "compute-bound")):
        rs = [r for r in good if r["kind"] == kind and r["status"] == "OK"]
        if rs:
            gm = math.exp(sum(math.log(r["ratio"]) for r in rs) / len(rs))
            pk = [r["pct_peak"] for r in rs if r.get("pct_peak")]
            print(f"{label:<14}: {len(rs)} cases, geomean Triton/torch speed = {gm:.2f}x ({verdict(gm)})"
                  + (f", mean {sum(pk)/len(pk):.0f}% of peak" if pk else ""))
    slow = [r for r in good if r["ratio"] < 0.5 and r["status"] == "OK"]
    if slow:
        print("Slower than half of torch: " + ", ".join(f"{r['bench']} {r['cfg']} ({r['ratio']:.2f}x)" for r in slow))
    nores = [r for r in rows if r["status"] == "OK" and not r.get("ratio") and r["bench"] != "launch_overhead"]
    if nores:
        print("No torch baseline: " + ", ".join(f"{r['bench']} {r['cfg']}" for r in nores))
    if bad:
        print("PROBLEMS:")
        for r in bad:
            print(f"  {r['status']:<8} {r['bench']} {r['cfg']}  {r.get('note', '')}")
    else:
        print("All cases ran and matched the PyTorch reference.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="smaller problem sizes")
    ap.add_argument("--only", default="", help="comma separated substrings of case names")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--json", default="", help="write all rows to this file")
    ap.add_argument("--timeout", type=int, default=1200, help="seconds per case")
    ap.add_argument("--peak-bw", type=float, default=DEFAULT_PEAKS["bw"], help="GB/s")
    ap.add_argument("--peak-fp32", type=float, default=DEFAULT_PEAKS["fp32"], help="TFLOPs")
    ap.add_argument("--peak-fp16", type=float, default=DEFAULT_PEAKS["fp16"], help="TFLOPs")
    ap.add_argument("--child", default="", help=argparse.SUPPRESS)
    ap.add_argument("--out", default="", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.child:
        run_child(args)
        return 0
    if args.list:
        print("\n".join(CASES))
        return 0

    peaks = {"bw": args.peak_bw, "fp32": args.peak_fp32, "fp16": args.peak_fp16}
    names = list(CASES)
    if args.only:
        pats = [p.strip() for p in args.only.split(",") if p.strip()]
        names = [n for n in names if any(p in n for p in pats)]
    props = torch.cuda.get_device_properties(0)
    print("=== Triton GFX900 benchmark ===")
    print(f"GPU: {props.name} ({getattr(props, 'gcnArchName', '?')}), {props.total_memory / 2**30:.1f} GiB")
    print(f"torch {torch.__version__}, triton {triton.__version__}, quick={args.quick}")
    print(f"peaks used: {peaks['bw']} GB/s, {peaks['fp32']} TF fp32, {peaks['fp16']} TF fp16 (override with --peak-*)")

    rows = []
    for n in names:
        print(f"\n[run] {n} ...", flush=True)
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
            out = tf.name
        cmd = [sys.executable, os.path.abspath(__file__), "--child", n, "--out", out]
        if args.quick:
            cmd.append("--quick")
        t0 = time.time()
        try:
            p = subprocess.run(cmd, stderr=subprocess.PIPE, text=True, timeout=args.timeout)
            err_tail = [l for l in p.stderr.splitlines() if l.strip()]
            if p.returncode == 0 and os.path.getsize(out) > 0:
                with open(out) as fh:
                    new = json.load(fh)
                print(f"      done in {time.time() - t0:.0f}s, {len(new)} rows")
            else:
                msg = next((l for l in reversed(err_tail) if "LLVM ERROR" in l or "Error" in l), err_tail[-1] if err_tail else "")
                status = "CRASH" if p.returncode < 0 or "LLVM ERROR" in p.stderr else "ERR"
                print(f"      {status} (rc={p.returncode}): {msg[:200]}")
                new = [{"bench": n, "cfg": "-", "status": status, "note": msg[:160], "kind": "bw", "peak": "bw"}]
        except subprocess.TimeoutExpired:
            print(f"      TIMEOUT after {args.timeout}s")
            new = [{"bench": n, "cfg": "-", "status": "TIMEOUT", "note": "", "kind": "bw", "peak": "bw"}]
        finally:
            if os.path.exists(out):
                os.unlink(out)
        rows += [finalize(r, peaks) for r in new]

    print_table(rows)
    print_summary(rows)
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(rows, fh, indent=1)
        print(f"\nJSON written to {args.json}")
    return 0 if all(r["status"] == "OK" for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
