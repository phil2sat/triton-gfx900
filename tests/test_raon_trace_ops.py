#!/usr/bin/env python3
"""Tests for the kineto trace attribution tool."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from raon_trace_ops import attribute, by_op  # noqa: E402


class TraceOpsTests(unittest.TestCase):
    def test_kernels_are_attributed_to_launching_op_and_shapes(self):
        events = [
            {"ph": "X", "cat": "cpu_op", "name": "aten::bmm", "args": {"External id": 7, "Input Dims": "[[16, 16, 16]]"}},
            {"ph": "X", "cat": "cpu_op", "name": "aten::mul", "args": {"External id": 8}},
            {"ph": "X", "cat": "kernel", "name": "Cijk_x", "dur": 4000, "args": {"External id": 7}},
            {"ph": "X", "cat": "kernel", "name": "Cijk_x", "dur": 6000, "args": {"External id": 7}},
            {"ph": "X", "cat": "kernel", "name": "mul_k", "dur": 1000, "args": {"External id": 8}},
            {"ph": "X", "cat": "kernel", "name": "orphan", "dur": 500, "args": {"External id": 99}},
        ]
        rows, total = attribute(events)
        self.assertAlmostEqual(total, 11.5)
        self.assertEqual(rows[0]["op"], "aten::bmm")
        self.assertEqual(rows[0]["calls"], 2)
        self.assertAlmostEqual(rows[0]["total_ms"], 10.0)
        self.assertEqual(rows[0]["dims"], "[[16, 16, 16]]")
        self.assertEqual(by_op(rows)[-1][0], "<unattributed>")


if __name__ == "__main__":
    unittest.main(verbosity=2)
