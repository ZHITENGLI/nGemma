"""Count FP32 low bits in the middle of each binade in a local embedding table."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from replay import WIDTH
from rescan import N, blocks, tokenizer, verify


def center_counts(a):
    """Per-row denominator and number of even values, excluding binade edges."""
    if a.ndim != 2 or a.dtype != np.dtype("<f4"):
        raise ValueError("Expected a matrix of little-endian FP32 embeddings")
    words = a.view("u4") & np.uint32(0x7FFFFFFF)
    t = words & np.uint32(0x7FFFFF)
    c = np.ldexp(np.float32(math.sqrt(a.shape[1])), (words >> 23).astype("i4") - 127)
    inside = (t >= 1 << 21) & (t < 3 << 21) & (c >= 0.38) & (c <= 1.7)
    return inside.sum(1), (inside & ((words & 1) == 0)).sum(1)


def summarize(n, even, deficit):
    if np.any(n == 0):
        raise ValueError("An ordinary row has no values in the central band")
    p = even / n
    return dict(
        rows=len(n),
        n=int(n.sum()),
        even=int(even.sum()),
        le625=int((8 * even <= 5 * n).sum()),
        pct=np.percentile(p, [0, 0.01, 1, 50, 99, 99.99, 100]).tolist(),
        d_ppm=float(deficit.mean() * 1e6),
        hist_p=np.histogram(p, bins=200, range=(0.0, 1.0))[0].tolist(),
    )


def measure(model, path, names):
    ordinary = np.zeros(N, dtype=bool)
    ordinary[list(names)] = True
    stats = []
    for start, a in blocks(model, path):
        x = a[ordinary[start : start + len(a)]]
        if len(x):
            n, even = center_counts(x)
            d = 1 - np.square(x, dtype=np.float64).sum(axis=1)
            stats.append((n, even, d))
    return summarize(*(np.concatenate(v) for v in zip(*stats)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=WIDTH)
    parser.add_argument("table", type=Path)
    parser.add_argument("tokenizer", type=Path)
    args = parser.parse_args()
    values = measure(args.model, args.table, tokenizer(args.tokenizer))
    expected = json.loads(Path(__file__).with_name("inputs.json").read_text())["vocabulary"]
    verify(values, expected[args.model])
    print(json.dumps(values, allow_nan=False))
