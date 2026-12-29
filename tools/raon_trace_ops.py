#!/usr/bin/env python3
"""Attribute GPU kernel time in a PyTorch (kineto) trace to the launching ATen op.

Usage: raon_trace_ops.py profiler_trace.json [--top 25]

Kernel events carry an "External id" that links them to the CPU op that launched
them. Input shapes are only shown if the trace was recorded with record_shapes.
The whole trace is loaded into memory (can be several GB for long profiles).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def attribute(events: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], float]:
    """Return rows (op, dims, kernel, calls, total_ms) sorted by time, and total kernel ms."""
    ops: dict[Any, tuple[str, str]] = {}
    for event in events:
        if event.get("ph") == "X" and event.get("cat") == "cpu_op":
            args = event.get("args") or {}
            if args.get("External id") is not None:
                ops[args["External id"]] = (str(event.get("name")), str(args.get("Input Dims", "")))
    groups: dict[tuple[str, str, str], list[float]] = defaultdict(lambda: [0, 0.0])
    total = 0.0
    for event in events:
        if event.get("ph") != "X" or event.get("cat") != "kernel":
            continue
        op, dims = ops.get((event.get("args") or {}).get("External id"), ("<unattributed>", ""))
        ms = float(event.get("dur", 0)) / 1000.0
        entry = groups[(op, dims, str(event.get("name", ""))[:70])]
        entry[0] += 1
        entry[1] += ms
        total += ms
    rows = [
        {"op": op, "dims": dims, "kernel": kernel, "calls": int(calls), "total_ms": ms}
        for (op, dims, kernel), (calls, ms) in groups.items()
    ]
    rows.sort(key=lambda row: row["total_ms"], reverse=True)
    return rows, total


def by_op(rows: list[dict[str, Any]]) -> list[tuple[str, int, float]]:
    groups: dict[str, list[float]] = defaultdict(lambda: [0, 0.0])
    for row in rows:
        groups[row["op"]][0] += row["calls"]
        groups[row["op"]][1] += row["total_ms"]
    return sorted(((op, int(c), ms) for op, (c, ms) in groups.items()), key=lambda item: item[2], reverse=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--top", type=int, default=25)
    args = parser.parse_args()
    events = json.loads(args.trace.read_text(encoding="utf-8")).get("traceEvents", [])
    rows, total = attribute(events)
    print(f"Total kernel time: {total:.0f} ms\n\nBy ATen op:")
    for op, calls, ms in by_op(rows)[: args.top]:
        print(f"  {100 * ms / max(total, 1e-9):5.1f}%  {ms:10.0f} ms  {calls:7d} calls  {op}")
    print("\nBy op + input shapes + kernel:")
    for row in rows[: args.top]:
        print(
            f"  {100 * row['total_ms'] / max(total, 1e-9):5.1f}%  {row['total_ms']:10.0f} ms  {row['calls']:7d} calls  "
            f"{row['op']} {row['dims']}  [{row['kernel']}]"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
