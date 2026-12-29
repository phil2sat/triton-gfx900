#!/usr/bin/env python3
"""Find slow rocBLAS/Tensile kernel choices for the GEMM shapes seen in the Raon profile.

For every shape and dtype it times the four operand layouts (N = row-major operand,
T = transposed view of a row-major tensor) and a contiguous-copy workaround, then
prints ms and TFLOP/s.  A layout that is many times slower than the others for the
same shape is a bad solution choice, not a lack of FLOPs.
"""

import sys
import torch

SHAPES = [  # (M, N, K) as seen in aten::mm of the profiled step
    (1024, 1536, 2048),
    (1024, 2048, 1536),
    (1024, 1536, 6144),
    (1024, 6144, 1536),
    (1024, 1536, 4096),
    (1024, 17, 6144),
]


def timeit(fn, iters=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def main() -> int:
    dtypes = [torch.bfloat16, torch.float32] if "--fp32" in sys.argv else [torch.bfloat16]
    print(f"{'shape (MxNxK)':<20} {'dtype':<9} {'layout':<8} {'ms':>9} {'TFLOP/s':>8}")
    for dt in dtypes:
        for m, n, k in SHAPES:
            a_row = torch.randn(m, k, device="cuda", dtype=dt)
            a_t = torch.randn(k, m, device="cuda", dtype=dt).t()      # A is a transposed view
            b_row = torch.randn(k, n, device="cuda", dtype=dt)
            b_t = torch.randn(n, k, device="cuda", dtype=dt).t()      # B is a transposed view
            cases = {
                "NN": lambda: a_row @ b_row,
                "NT": lambda: a_row @ b_t,
                "TN": lambda: a_t @ b_row,
                "TT": lambda: a_t @ b_t,
                "TN+copy": lambda: a_t.contiguous() @ b_row,
            }
            for name, fn in cases.items():
                ms = timeit(fn)
                print(f"{m}x{n}x{k:<12} {str(dt)[6:]:<9} {name:<8} {ms:9.3f} {2 * m * n * k / ms / 1e9:8.2f}")
            print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
