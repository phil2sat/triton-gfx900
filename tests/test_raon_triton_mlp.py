#!/usr/bin/env python3
"""Numerical tests for Raon-1 Nano's FP32 SwiGLU Triton operator."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PLUGIN_SOURCE = Path(__file__).resolve().parents[1] / "plugins" / "axolotl-raon1-nano"
sys.path.insert(0, str(PLUGIN_SOURCE))

try:
    import torch
    import torch.nn.functional as F
    from raon_triton_mlp import (
        _lora_mlp_projection_args,
        raon_swiglu_backward,
        raon_swiglu_forward,
    )
except ImportError as error:
    torch = None
    IMPORT_ERROR = error
else:
    IMPORT_ERROR = None


@unittest.skipIf(torch is None, f"PyTorch/Triton unavailable: {IMPORT_ERROR}")
class RaonSwiGLUTests(unittest.TestCase):
    def _run_parity(self, device: str, dtype: "torch.dtype") -> None:
        torch.manual_seed(19)
        gate = torch.randn(2, 7, 37, device=device, dtype=dtype, requires_grad=True)
        up = torch.randn(2, 7, 37, device=device, dtype=dtype, requires_grad=True)
        reference_gate = gate.detach().clone().requires_grad_(True)
        reference_up = up.detach().clone().requires_grad_(True)
        upstream = torch.randn_like(gate)

        actual = raon_swiglu_forward(gate, up)
        expected = (F.silu(reference_gate.float()) * reference_up.float()).to(dtype)
        expected.backward(upstream)

        tolerance = 2e-3 if dtype == torch.float16 else 2e-6
        torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
        backward_output, grad_gate, grad_up = raon_swiglu_backward(
            upstream, gate.detach(), up.detach()
        )
        torch.testing.assert_close(backward_output, expected.detach(), rtol=tolerance, atol=tolerance)
        torch.testing.assert_close(
            grad_gate, reference_gate.grad, rtol=tolerance * 4, atol=tolerance * 4
        )
        torch.testing.assert_close(
            grad_up, reference_up.grad, rtol=tolerance * 4, atol=tolerance * 4
        )

    def test_lora_projection_arguments_exclude_dropout_module(self) -> None:
        parameters = tuple(object() for _ in range(9))
        actual = _lora_mlp_projection_args(parameters)
        self.assertEqual(len(actual), 8)
        self.assertEqual(actual, (*parameters[:7], parameters[8]))

    def test_lora_projection_arguments_reject_unexpected_layout(self) -> None:
        with self.assertRaisesRegex(ValueError, "exactly nine values"):
            _lora_mlp_projection_args(tuple(object() for _ in range(8)))

    def test_cpu_fp32_forward_backward(self) -> None:
        self._run_parity("cpu", torch.float32)

    def test_cpu_fp16_forward_backward(self) -> None:
        self._run_parity("cpu", torch.float16)

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "GPU/HIP required")
    def test_gpu_fp32_forward_backward(self) -> None:
        self._run_parity("cuda", torch.float32)

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "GPU/HIP required")
    def test_gpu_fp16_forward_backward(self) -> None:
        self._run_parity("cuda", torch.float16)


if __name__ == "__main__":
    unittest.main()
