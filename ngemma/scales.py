"""NumPy implementation of the partitionable Threefry scale sequence.

For the derivation, start with quantile(). The calibrated FP32 maps below
preserve intermediate rounding when comparing with released gain vectors.
See docs/method.md for the two levels of precision.
"""
from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np

U = np.uint32
F = np.float32


def quantile(u, delta=0.05):
    """Scalar reference for a standard normal restricted to [1−δ, 1+δ]."""
    if not 0 <= u < 1 or not 0 < delta < 1:
        raise ValueError("Expected 0 ≤ u < 1 and 0 < delta < 1")
    normal = NormalDist()
    lo, hi = normal.cdf(1 - delta), normal.cdf(1 + delta)
    return normal.inv_cdf(lo + (hi - lo) * float(u))


def perm(key, i):
    """Threefry2x32 on one counter or an array of low words."""
    # Splits use a scalar counter. Uniform draws have at most 2**32 elements.
    high = U(0) if isinstance(i, np.ndarray) else U(i >> 32)
    low = i if isinstance(i, np.ndarray) else U(i & 0xFFFFFFFF)
    x, y = map(U, key)
    ks = x, y, x ^ y ^ U(0x1BD11BDA)
    with np.errstate(over="ignore"):
        a = x + high
        b = y + low
        for n in range(20):
            r = U((13, 15, 26, 6, 17, 29, 16, 24)[n % 8])
            a = a + b
            b = ((b << r) | (b >> (U(32) - r))) ^ a
            if n % 4 == 3:
                j = n // 4 + 1
                a = a + ks[j % 3]
                b = b + ks[(j + 1) % 3] + U(j)
        return a, b


def word(k, i):
    x, y = perm(k, i)
    return x ^ y


def bf(x):
    """Round finite FP32 values to BF16 words, ties to even."""
    n = np.asarray(x, dtype="f4").view("u4")
    return (n + U(32767) + ((n >> U(16)) & U(1))) >> U(16)


# k = -9 to -3. Normalized fractional part m, quadratic evaluated on its top 12 bits.
TABLE = np.array(
    [
        (24, -11808, 4182498),
        (26, -11776, 2085356),
        (30, -11712, 1036802),
        (100, -11648, 512562),
        (166, -11456, 250506),
        (296, -11104, 119606),
        (537, -10496, 54400),
    ],
    dtype=np.int64,
)
HORNER = np.array(
    [
        2.810226362726098e-08,
        3.432739390518691e-07,
        -3.523387704262859e-06,
        -4.391506536194356e-06,
        0.00021858086984138936,
        -0.001253725029528141,
        -0.004177681636065245,
        0.24664072692394257,
        1.5014094114303589,
    ],
    dtype=np.float32,
)


def radius(u, expert=False):
    """Map one or many FP32 uniform variates into the inferred matrix scale."""
    u = np.asarray(u, dtype=np.float32)
    if not np.all((u >= 0) & (u < 1)):
        raise ValueError("Uniform variates must lie in [0,1)")
    lower, width = (11289623, 324765) if expert else (11037526, 811918)
    x = (F(lower) + F(width) * u) * F(2 ** -24)
    t = F(1) - x * x
    frac, k = np.frexp(t.astype(np.float64) - 0.5)
    if not np.all((k >= -9) & (k <= -3)):
        raise ValueError("Out of calibrated range")
    a, b, c = np.moveaxis(TABLE[k + 9], -1, 0)
    mant = ((frac * 2 - 1) * (1 << 24)).astype(np.int64)
    num = a * (mant >> 12) ** 2 + b * mant + (c << 24)
    shift = 13 - k.astype(np.int64)
    code = -((-num) >> shift)
    w = code.astype(np.float32) * F(2 ** -24) * F(math.log(2)) - F(2.5)
    p = HORNER[0]
    for coeff in HORNER[1:]:
        p = p * w + coeff
    return (p * x) * F(math.sqrt(2))


POLY = np.array(
    [
        (-1048576, 41472, -598016, 8947968, 23),
        (-524288, 31744, -557056, 8659072, 23),
        (0, 239360, -2093056, 16777088, 24),
    ],
    dtype=np.int64,
)


def reciprocal(s):
    """Calibrated FP32 reciprocal on the scale interval."""
    s = np.asarray(s, dtype="f4")
    i = np.where(s < 0.96875, 0, np.where(s < 1, 1, 2))
    origin, a, b, c, k = np.moveaxis(POLY[i], -1, 0)
    t = s.view("i4").astype("i8") - 0x3F800000 - origin
    code = (a * (t >> 8) ** 2 + (b * t << 4) + (c << 24)) >> 24
    v = np.ldexp(np.maximum(code, 1 << 23).astype("f4"), -k.astype("i4"))
    return v + v * (F(1) - s * v)


# (layers, hidden, stride, attention period, first layer using a shared KV)
SPECS = {
    "E2B": (35, 1536, 5, 5, 15),
    "E4B": (42, 2560, 5, 6, 24),
    "12B": (48, 3840, 4, 6, 48),
    "26B-A4B": (30, 2816, 7, 6, 30),
    "31B": (60, 5376, 4, 6, 60),
}


def uniforms(key, count):
    words = word(key, np.arange(count, dtype=np.uint32))
    return (words >> U(9)).astype("f4") * F(2.0 ** -23)


def slot_keys(n, seed=42):
    """Keep child 0 and use child 1 to draw the current slot."""
    if not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2 ** 32:
        raise ValueError("Expected a 32-bit unsigned seed")
    key = (0, seed)
    keys = []
    for _ in range(n):
        keys.append(perm(key, 1))
        key = perm(key, 0)
    return keys


def qk_slots(model):
    """Return the source KV layer, gain-stream index and nominal QK product."""
    n, _, _, period, first_shared = SPECS[model]
    i = np.arange(n)
    full = i % period == period - 1
    if model.startswith("E"):
        last = first_shared - 1
        source = np.where(i < last - 1, i, last - 1 + full.astype(int))
        early = i if model == "E2B" else (i % 6) * 4 + i // 6
        slot = np.where(source >= last - 1, last - source, early + 2)
    else:
        slot = (i % 6) * (n // 6) + i // 6
        source = i
    return source, slot, np.where(full, F(0.0625), F(0.125))


class Scales:
    """Predicted multipliers and gains for one model with zero-based indices."""

    def __init__(self, model, seed=42):
        self.name = model
        self.n, self.width, self.stride, self.period, self.first_shared = SPECS[model]
        keys = slot_keys(self.n * self.stride, seed)
        self.u = np.array([uniforms(k, 1)[0] for k in keys], dtype="f4")
        self.s = radius(self.u)
        self.h = reciprocal(self.s)
        self.source, self.qindex, self.product = qk_slots(model)
        self.q = F(0.95) + self.u[self.qindex] * (F(1.05) - F(0.95))
        self.k = (reciprocal(self.q) * self.product - F(1)) + F(1)
        if model == "26B-A4B":
            self.router_s = radius(np.stack([uniforms(k, self.width) for k in keys[3::7]]))
            self.expert_s = radius(
                np.stack([uniforms(k, 128) for k in keys[4::7]]), expert=True
            )
            self.router = F(32) * reciprocal(self.router_s)
            self.expert = reciprocal(self.expert_s)

    def slots(self, i):
        if not 0 <= i < self.n:
            raise IndexError(i)
        base = i * self.stride
        names = (
            ("qkv", "o", "expert_gate_up", "router_columns", "expert_down", "down", "gate_up")
            if self.stride == 7
            else ("qkv", "o", "gate_up", "down", "ple")[: self.stride]
        )
        return {name: base + j for j, name in enumerate(names)}

    def describe(self, i):
        slots = self.slots(i)
        scalars = {
            k: float(self.s[s])
            for k, s in slots.items()
            if k not in ("router_columns", "expert_down")
        }
        return {
            "layer": i,
            "slots": slots,
            "multipliers": scalars,
            "qk_index": int(self.qindex[i]),
            "kv_source": int(self.source[i]),
            "q": float(self.q[i]),
            "k": float(self.k[i]),
            "qk_product": float(self.product[i]),
        }
