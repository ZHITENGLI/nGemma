"""Derive the small radius table directly from local checkpoint shards."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

from .experiment import COLUMNS, summarize

PROJECTIONS = {
    "q": "self_attn.q_proj.weight",
    "k": "self_attn.k_proj.weight",
    "v": "self_attn.v_proj.weight",
    "o": "self_attn.o_proj.weight",
    "gate": "mlp.gate_proj.weight",
    "up": "mlp.up_proj.weight",
    "down": "mlp.down_proj.weight",
    "ple": "per_layer_projection.weight",
}


def _sum_squares(a):
    return float(np.einsum("...i,...i->...", a, a, dtype="float64").sum(dtype="float64"))


def projection_radius(model, key, work_elements=2 ** 20):
    """Compute ‖W‖F / √(output width) with bounded row reads."""
    m, n = model.index[key][-1]["shape"]
    step = max(1, work_elements // n)
    squared = math.fsum(
        _sum_squares(model.read(key, slice(lo, lo + step))) for lo in range(0, m, step)
    )
    return math.sqrt(squared / m)


def measurements(model):
    """Measure before applying any predicted factor. Retain no expert IDs."""
    for layer in range(model.g.n):
        prefix = f"layers.{layer}."
        for role, name in PROJECTIONS.items():
            if prefix + name in model.index:
                yield layer, role, projection_radius(model, prefix + name)
        if model.g.stride == 7:
            name = prefix + "experts.gate_up_proj"
            count, rows, _ = model.index[name][-1]["shape"]
            if count != 128 or rows % 2:
                raise ValueError("Expected [128, 2*intermediate, hidden] for expert gate/up")
            halves = {"expert_gate": [], "expert_up": []}
            for e in range(count):
                data = model.read(name, e)
                for key, side in zip(halves, np.split(data, 2, axis=0)):
                    halves[key].append(math.sqrt(_sum_squares(side) / len(side)))
            for key, radii in halves.items():
                for value in sorted(radii):
                    yield layer, key, value


def measure(model, output):
    """Check the full inventory, then write to a new file."""
    path = Path(output)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    if model.root.resolve() in path.resolve().parents:
        raise ValueError("Keep measurement files outside the source directory")
    rows = list(measurements(model))
    stats, _ = summarize(rows, model.g)
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(COLUMNS)
        writer.writerows((model.g.name, *r) for r in rows)
    return stats
