"""Numerical tests for the PyTorch chunked Raon RDA implementation."""

import unittest
import torch

from raon_fast_rda import chunk_rda


def recurrent_reference(q, k, v, log_alpha, beta, state=None):
    batch, sequence, heads, key_dim = q.shape
    value_dim = v.shape[-1]
    recurrent_state = (
        torch.zeros(
            batch, heads, value_dim, key_dim, dtype=torch.float32, device=q.device
        )
        if state is None
        else state.float()
    )
    outputs = []
    for token_index in range(sequence):
        decay = log_alpha[:, token_index].float().exp().unsqueeze(-2)
        decayed_state = recurrent_state * decay
        key_t = k[:, token_index].float()
        query_t = q[:, token_index].float()
        value_t = v[:, token_index].float()
        prediction = torch.einsum("bhvk,bhk->bhv", decayed_state, key_t)
        error = value_t - prediction
        update = beta[:, token_index].float()[..., None, None]
        recurrent_state = decayed_state + (
            update * error.unsqueeze(-1) * key_t.unsqueeze(-2)
        )
        outputs.append(torch.einsum("bhvk,bhk->bhv", recurrent_state, query_t))
    return torch.stack(outputs, dim=1).to(v.dtype), recurrent_state


class ChunkRdaTests(unittest.TestCase):
    def _make_inputs(self, sequence=19):
        torch.manual_seed(1234)
        batch, heads, key_dim, value_dim = 1, 2, 8, 6
        return [
            torch.randn(batch, sequence, heads, key_dim),
            torch.randn(batch, sequence, heads, key_dim),
            torch.randn(batch, sequence, heads, value_dim),
            -torch.rand(batch, sequence, heads, key_dim),
            torch.sigmoid(torch.randn(batch, sequence, heads)),
            torch.randn(batch, heads, value_dim, key_dim),
        ]

    def test_forward_and_state_match_serial_reference(self):
        for sequence in (1, 7, 16, 19, 33):
            for chunk_size in (1, 4, 8, 16):
                with self.subTest(sequence=sequence, chunk_size=chunk_size):
                    q, k, v, decay, beta, state = self._make_inputs(sequence)
                    expected_out, expected_state = recurrent_reference(
                        q, k, v, decay, beta, state
                    )
                    actual_out, actual_state = chunk_rda(
                        q, k, v, decay, beta, state, chunk=chunk_size
                    )
                    torch.testing.assert_close(actual_out, expected_out, rtol=2e-5, atol=2e-5)
                    torch.testing.assert_close(actual_state, expected_state, rtol=2e-5, atol=2e-5)

    def test_gradients_match_serial_reference(self):
        values = self._make_inputs(sequence=19)
        reference_inputs = [value.detach().clone().requires_grad_() for value in values]
        chunked_inputs = [value.detach().clone().requires_grad_() for value in values]
        expected_out, expected_state = recurrent_reference(*reference_inputs)
        (expected_out.square().mean() + expected_state.square().mean()).backward()
        actual_out, actual_state = chunk_rda(*chunked_inputs, chunk=8)
        (actual_out.square().mean() + actual_state.square().mean()).backward()
        for index, (expected, actual) in enumerate(zip(reference_inputs, chunked_inputs)):
            with self.subTest(input_index=index):
                self.assertIsNotNone(expected.grad)
                self.assertIsNotNone(actual.grad)
                torch.testing.assert_close(actual.grad, expected.grad, rtol=5e-5, atol=5e-5)

    def test_none_initial_state(self):
        q, k, v, decay, beta, _ = self._make_inputs(sequence=11)
        expected_out, expected_state = recurrent_reference(
            q, k, v, decay, beta, state=None
        )
        actual_out, actual_state = chunk_rda(
            q, k, v, decay, beta, state=None, chunk=8
        )
        torch.testing.assert_close(actual_out, expected_out, rtol=2e-5, atol=2e-5)
        torch.testing.assert_close(actual_state, expected_state, rtol=2e-5, atol=2e-5)

    def test_invalid_chunk_is_rejected(self):
        q, k, v, decay, beta, state = self._make_inputs(sequence=4)
        with self.assertRaises(ValueError):
            chunk_rda(q, k, v, decay, beta, state, chunk=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
