#!/usr/bin/env python3
"""GFX900 BF16 forward/backward smoke test for the chunked Raon RDA adapter."""

from __future__ import annotations

import sys

import torch

from therock_raon_rda import CHUNK_SIZE, chunked_rda


def reference_rda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_alpha: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor | None,
):
    """Reference Raon RDA recurrence, retained only for this short smoke test."""
    batch, sequence, heads, key_dim = k.shape
    value_dim = v.shape[-1]
    if state is None:
        state = torch.zeros(
            batch,
            heads,
            value_dim,
            key_dim,
            dtype=torch.float32,
            device=q.device,
        )
    else:
        state = state.float()

    output = torch.empty(
        batch,
        sequence,
        heads,
        value_dim,
        dtype=torch.float32,
        device=q.device,
    )
    qf = q.float()
    kf = k.float()
    vf = v.float()
    beta_f = beta.float()

    for token_index in range(sequence):
        state = state * torch.exp(log_alpha[:, token_index]).unsqueeze(-2)
        predicted = torch.einsum("bhvk,bhk->bhv", state, kf[:, token_index])
        error = vf[:, token_index] - predicted
        state = state + beta_f[:, token_index][..., None, None] * torch.einsum(
            "bhv,bhk->bhvk",
            error,
            kf[:, token_index],
        )
        output[:, token_index] = torch.einsum(
            "bhvk,bhk->bhv",
            state,
            qf[:, token_index],
        )

    return output.to(v.dtype), state


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def main() -> int:
    if torch.version.hip is None or not torch.cuda.is_available():
        raise RuntimeError("The Raon RDA smoke test requires the TheRock ROCm runtime.")

    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    architecture = str(getattr(props, "gcnArchName", "")).split(":", maxsplit=1)[0].lower()
    require(architecture == "gfx900", f"Expected gfx900, detected {architecture!r}.")

    batch, sequence, heads, dimension = 1, 128, 16, 128
    dtype = torch.bfloat16
    generator = torch.Generator(device=device)
    generator.manual_seed(20261203)

    q = torch.randn(
        batch, sequence, heads, dimension,
        device=device, dtype=dtype, generator=generator,
    )
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    q = torch.nn.functional.normalize(q.float(), dim=-1).to(dtype) * (dimension ** -0.5)
    k = torch.nn.functional.normalize(k.float(), dim=-1).to(dtype)
    log_alpha = (
        -torch.rand(
            batch, sequence, heads, dimension,
            device=device, dtype=torch.float32, generator=generator,
        ) * 0.05
    ).contiguous()
    beta = torch.sigmoid(
        torch.randn(
            batch, sequence, heads,
            device=device, dtype=torch.float32, generator=generator,
        )
    ).to(dtype).contiguous()

    # Compare the BF16 chunked result to the original recurrence without
    # retaining the reference autograd graph.
    with torch.no_grad():
        expected, _ = reference_rda(q, k, v, log_alpha, beta, None)

    q_grad = q.detach().requires_grad_(True)
    k_grad = k.detach().requires_grad_(True)
    v_grad = v.detach().requires_grad_(True)
    decay_grad = log_alpha.detach().requires_grad_(True)
    beta_grad = beta.detach().requires_grad_(True)

    torch.cuda.reset_peak_memory_stats(device)
    actual, final_state = chunked_rda(
        q_grad,
        k_grad,
        v_grad,
        decay_grad,
        beta_grad,
        None,
        reference_rda,
    )
    require(final_state is None, "Training must not retain an inference final state.")
    require(actual.shape == expected.shape, "Chunked RDA output shape mismatch.")
    require(actual.dtype == dtype, f"Chunked RDA changed the output dtype: {actual.dtype}.")
    require(actual.device == device, "Chunked RDA output left cuda:0.")

    max_error = (actual.detach().float() - expected.float()).abs().max().item()
    torch.testing.assert_close(actual.detach(), expected, atol=0.08, rtol=0.08)

    loss = actual.float().square().mean()
    loss.backward()
    gradients = (q_grad.grad, k_grad.grad, v_grad.grad, decay_grad.grad, beta_grad.grad)
    for name, gradient in zip(("q", "k", "v", "log_alpha", "beta"), gradients):
        require(gradient is not None, f"RDA backward did not produce the {name} gradient.")
        require(torch.isfinite(gradient).all().item(), f"RDA backward produced non-finite {name} gradients.")

    torch.cuda.synchronize(device)
    peak_memory_mib = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    print(f"GPU: {props.name} ({architecture})")
    print(f"RDA dtype: {dtype}")
    print(f"RDA chunk size: {CHUNK_SIZE}")
    print(f"Maximum forward error versus the FP32 reference: {max_error:.6f}")
    print(f"Peak allocated memory: {peak_memory_mib:.1f} MiB")
    print("GFX900 BF16 chunked Raon RDA forward/backward: PASS")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise
