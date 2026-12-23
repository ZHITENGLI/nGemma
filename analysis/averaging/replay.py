"""Reconstruct a candidate initial embedding direction and measure a local FP32 row.

Python 3.9+. No downloads. Use measure(model, token_id, iterable_of_floats) or
pass a single little-endian FP32 row on disk with --row. No weights are bundled.
"""
import argparse
import hashlib
import json
import math
import statistics
import struct
from pathlib import Path

WIDTH = {"E2B": 1536, "E4B": 2560, "26B-A4B": 2816, "31B": 5376}
MASK = 0xFFFFFFFF


def threefry(key, i, j):
    """Threefry2x32 stream used by the embedding hypothesis."""
    a, b = key
    keys = a, b, a ^ b ^ 0x1BD11BDA
    x, y = (i + a) & MASK, (j + b) & MASK
    for r in range(20):
        shift = (13, 15, 26, 6, 17, 29, 16, 24)[r % 8]
        x = (x + y) & MASK
        y = (((y << shift) | (y >> (32 - shift))) & MASK) ^ x
        if r % 4 == 3:
            step = 1 + r // 4
            x = (x + keys[step % 3]) & MASK
            y = (y + keys[(step + 1) % 3] + step) & MASK
    return x, y


def embedding_key(seed):
    if seed not in (42, 43):
        raise ValueError("Use 42 or control 43")
    scope = hashlib.sha1(b"transformerembedder" + bytes([1])).digest()
    key = (0, seed)
    for label in (1, 0, int.from_bytes(scope[:4], "big")):
        key = threefry(key, 0, label)
    return key


def initial(model, token_id, seed=42):
    """Return a candidate unit vector, before training and release rounding."""
    if not isinstance(token_id, int) or not 0 <= token_id < 262144:
        raise ValueError("Invalid embedding row index")
    h = WIDTH[model]
    key = embedding_key(seed)
    inv = statistics.NormalDist().inv_cdf
    values = []
    for idx in range(token_id * h, (token_id + 1) * h):
        u, v = threefry(key, idx >> 32, idx & MASK)
        b = (u ^ v) >> 9
        values.append(inv((b + 0.5) / (1 << 23)))
    norm = math.sqrt(math.fsum(x * x for x in values))
    return [x / norm for x in values]


def measure(model, token_id, row):
    """Return scalar statistics. Geometry assumes an ordinary row of target norm one."""
    w = list(map(float, row))
    if len(w) != WIDTH[model] or not all(map(math.isfinite, w)):
        raise ValueError("Supply one finite full-width row in input channel order")
    squared = math.fsum(x * x for x in w)
    if not 0 < squared or not math.isfinite(squared):
        raise ValueError("The row must have positive finite norm")
    radius = math.sqrt(squared)
    d = 1 - squared

    def cosine(seed):
        z = initial(model, token_id, seed)
        return math.fsum(x * y for x, y in zip(z, w)) / radius

    def deg(x):
        return math.degrees(math.acos(min(1.0, max(-1.0, x))))

    def interval(angle, cap):
        return [max(0.0, angle - cap), min(180.0, angle + cap)]

    similarity = cosine(42)
    alpha = deg(similarity)
    result = dict(
        model=model,
        token_id=token_id,
        squared_norm=squared,
        cosine=similarity,
        net_deg=alpha,
        seed43_deg=deg(cosine(43)),
        d_ppm=d * 1e6,
    )
    # E2B and E4B sit within a fraction of a ppm of the constraint.
    # Do not convert rounding residuals into a purported merge angle.
    if model in ("26B-A4B", "31B") and 0 <= d < 1:
        half = deg(radius)
        result.update(
            pair_distance_pct=200 * math.sqrt(d),
            pair_deg=2 * half,
            bounds_two=interval(alpha, half),
            bounds_four=interval(alpha, deg((1 - 2 * d) / radius)),
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=WIDTH)
    p.add_argument("token_id", type=int)
    p.add_argument("--row", type=Path, help="One little-endian FP32 row without a header")
    args = p.parse_args()
    h = WIDTH[args.model]
    if args.row:
        if args.row.stat().st_size != 4 * h:
            p.error("Expected a %d-byte file with a single row" % (4 * h))
        w = struct.unpack("<%df" % h, args.row.read_bytes())
        result = measure(args.model, args.token_id, w)
    else:
        x = initial(args.model, args.token_id)
        result = dict(
            model=args.model,
            token_id=args.token_id,
            width=h,
            candidate_norm=math.sqrt(math.fsum(z * z for z in x)),
            first_six=x[:6],
        )
    print(json.dumps(result, indent=2, allow_nan=False))
