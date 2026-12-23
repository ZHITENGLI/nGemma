"""Check a native Gemma 4 Base OCDBT directory against the reported statistics.

No remote paths, model downloads or training. Only per-matrix summaries are printed.
The list of supported initial directions is fixed before reading the checkpoint.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from profiles import DEPTHS, ROLES
from replay import WIDTH, threefry
from rescan import RangeReader, normal_tables, random_bins, test_stream

HERE = Path(__file__).resolve().parent
STEP = 1 << 19
BINS = np.arange(41, dtype=np.float64) * 0.002


def scopes(model, layer):
    """List native arrays, in particular the order within fused arrays."""
    mlp = "mlp2" if model == "26B-A4B" else "mlp"
    yield "attn.q_einsum", ("q",)
    yield "attn.attn_vec_einsum", ("o",)
    if layer % 6 == 5:
        yield "attn.k_einsum", ("k",)
    else:
        yield "attn.kv_einsum", ("k", "v")
    yield mlp + ".linear", ("down",)
    yield mlp + ".gating_einsum", ("gate", "up")


def matrix_key(scope, layer, seed=42):
    """Candidate Flax-style path, group number and draw number."""
    path = f"transformerstacked_layersattention_type_{layer % 6}" + scope.replace(".", "")
    digest = hashlib.sha1(path.encode("ascii") + bytes([2])).digest()
    key = (0, seed)
    for word in (1, 0, layer // 6, int.from_bytes(digest[:4], "big")):
        key = threefry(key, 0, word)
    return key


def unique(y, x, scale):
    """Reject coordinates whose FP32 products cannot be uniquely inverted.

    Below one, keep or reject an entire even/odd pair to avoid selecting on parity.
    Above one, check both neighbours in the right-hand window.
    """
    words = x.view("u4")
    if scale < 1:
        p = words & np.uint32(0xFFFFFFFE)
        left = (p - np.uint32(1)).view("f4") * scale
        even = p.view("f4") * scale
        odd = (p + np.uint32(1)).view("f4") * scale
        right = (p + np.uint32(2)).view("f4") * scale
        return (x * scale == y) & (left < even) & (even < odd) & (odd < right)
    left = (words - np.uint32(1)).view("f4") * scale
    right = (words + np.uint32(1)).view("f4") * scale
    return (x * scale == y) & (left < y) & (y < right)


def right_profile(raw, multiplier, width):
    """Count even/odd low bits just above powers of two, in 40 equal-width bins."""
    if raw.dtype != np.dtype("<f4") or raw.ndim != 1:
        raise ValueError("Expected a vector of little-endian FP32 values")
    scale = np.float32(multiplier)
    root = math.sqrt(width)
    y = np.abs(raw)
    x = y / scale
    words = x.view("u4")
    exponent = (words >> 23).astype("i4") - 127
    significand = words & np.uint32(0x7FFFFF)
    # In this region the lower edge c=2**exponent is the only relevant boundary.
    lo = math.ceil(math.log2(0.32 / root))
    hi = math.floor(math.log2(2.8 / root))
    candidate = np.flatnonzero((exponent >= lo) & (exponent <= hi) & (significand >= 8))
    spacing = np.exp2(exponent[candidate].astype("f8") - 23) * root
    z = significand[candidate] * spacing
    keep = z < BINS[-1]
    idx = candidate[keep]
    good = unique(y[idx], x[idx], scale)
    zone = np.searchsorted(BINS, z[keep][good], side="right") - 1
    ids = 2 * zone + (words[idx[good]] & 1)
    return np.bincount(ids.astype(np.intp), minlength=80).reshape(40, 2)


def open_native(directory):
    import tensorstore as ts

    if not directory.is_dir():
        raise ValueError("Expected a local OCDBT parameter directory")
    ctx = ts.Context(
        {
            "file_io_concurrency": {"limit": 1},
            "data_copy_concurrency": {"limit": 1},
            "cache_pool": {"total_bytes_limit": 4194304},
        }
    )
    return ts.KvStore.open(
        dict(driver="ocdbt", base=directory.resolve().as_uri() + "/"), context=ctx
    ).result()


def blocks(kv, addr, roles, requested):
    """Read one zstd block at a time. The fused array retains one flat counter."""
    import zstandard as zstd

    meta = json.loads(kv[addr + "/.zarray"])
    if not (
        meta["shape"] == meta["chunks"]
        and meta["dtype"] == "<f4"
        and meta["order"] == "C"
        and meta["compressor"]["id"] == "zstd"
    ):
        raise ValueError("Expected a single C-order zstd FP32 chunk at " + addr)
    if len(roles) > 1 and meta["shape"][0] != len(roles):
        raise ValueError("Unexpected fused dimension at " + addr)
    size = math.prod(meta["shape"]) // len(roles)
    if size % 2:
        raise ValueError("Expected an even number of elements")
    buf = np.empty(STEP, "<f4")
    tag = ".".join("0" for _ in meta["shape"])
    reader = RangeReader(kv, addr + "/" + tag)
    decoder = zstd.ZstdDecompressor(max_window_size=33554432)
    with decoder.stream_reader(reader, read_size=8388608, closefd=False) as fp:
        for position, role in enumerate(roles):
            if not requested.intersection(roles[position:]):
                return
            for i in range(0, size, STEP):
                chunk = buf[: min(STEP, size - i)]
                if fp.readinto(memoryview(chunk).cast("B")) != chunk.nbytes:
                    raise EOFError("Incomplete FP32 chunk at " + addr)
                if role in requested:
                    yield role, size, position * size + i, chunk


def dot(a, b):
    return float(np.einsum("i,i->", a, b, dtype="f8"))


def products(raw, key, start, tables):
    normal, trunc = tables
    indices = random_bins(42, start, len(raw), key=key)
    x, y = trunc[indices], normal[indices]
    p = raw.astype("f8")
    even = dot(p[::2], x[::2])
    odd = dot(p[1::2], x[1::2])
    swapped = dot(p[::2], x[1::2]) + dot(p[1::2], x[::2])
    return np.array([dot(x, x), even, odd, swapped, dot(y, y), dot(p, y)])


def angles(ss, values):
    sx, even, odd, swapped, sy, normal = values
    norm = math.sqrt(ss * sx)

    def angle(c):
        return math.degrees(math.acos(max(-1.0, min(1.0, c))))

    return dict(
        deg=angle((even + odd) / norm),
        normal_deg=angle(normal / math.sqrt(ss * sy)),
        swapped_deg=angle(swapped / norm),
        even_dot=even / norm,
        odd_dot=odd / norm,
    )


def check(args):
    model = args.model
    prior = json.loads((HERE / "matrix-inputs.json").read_text())[model]
    supported = {(z["layer"], z["role"]): z for z in prior}
    dense = json.loads((HERE / "inputs.json").read_text())["dense"]
    reference = {(z["layer"], z["role"]): z for z in dense if z["model"] == model}
    selected = set(ROLES if args.roles is None else args.roles)
    layers = list(range(DEPTHS[model]) if args.layers is None else dict.fromkeys(args.layers))
    if not all(0 <= i < DEPTHS[model] for i in layers):
        raise ValueError("Layer index outside this model")
    if args.scales:
        from ngemma.scales import Scales

        scales = Scales(model)
    expected = {(i, r) for i, r in reference if i in layers and r in selected}
    if not expected:
        raise ValueError("No matching projections. Full attention has no separate V.")
    kv = open_native(args.params)
    test_stream()
    tables = (
        normal_tables() if not args.counts_only and expected.intersection(supported) else None
    )
    done = set()
    for layer in layers:
        for scope, roles in scopes(model, layer):
            requested = selected.intersection(roles)
            if not requested:
                continue
            key = matrix_key(scope, layer)
            addr = f"layer_{layer}.{scope}.w"
            counts = {role: np.zeros((40, 2), dtype="i8") for role in requested}
            terms = {role: np.zeros(6, dtype="f8") for role in requested}
            ss = dict.fromkeys(requested, 0.0)
            lengths = dict.fromkeys(requested, 0)
            for role, size, start, raw in blocks(kv, addr, roles, requested):
                r = reference[layer, role]
                width = size // WIDTH[model] if role in ("down", "o") else WIDTH[model]
                assert r["width"] == width
                scale = r["scale"]
                if args.scales:
                    slot = (
                        "qkv"
                        if role in ("q", "k", "v")
                        else "gate_up"
                        if role in ("gate", "up")
                        else role
                    )
                    assert scale == float(scales.s[scales.slots(layer)[slot]])
                ss[role] += dot(raw, raw)
                lengths[role] += len(raw)
                counts[role] += right_profile(raw, scale, width)
                if tables is not None and (layer, role) in supported:
                    terms[role] += products(raw, key, start, tables)
            for role in sorted(requested):
                r = reference[layer, role]
                tag = (layer, role)
                assert lengths[role] == size
                d = 1 - ss[role] * r["width"] / size / (r["scale"] ** 2)
                assert math.isclose(d, r["measured"], abs_tol=3e-11), (tag, d)
                np.testing.assert_array_equal(counts[role], r["counts"], err_msg=str(tag))
                report = dict(
                    model=model,
                    layer=layer,
                    role=role,
                    d_ppm=d * 1e6,
                    bins_verified=40,
                    init_to_release_deg=None,
                )
                if tables is not None and tag in supported:
                    result = angles(ss[role], terms[role])
                    ref = supported[tag]
                    assert ref["n"] == size
                    for field, v in result.items():
                        assert math.isclose(v, ref[field], abs_tol=2e-9, rel_tol=1e-11), (
                            tag,
                            field,
                            v,
                        )
                    report["init_to_release_deg"] = result["deg"]
                print(json.dumps(report, allow_nan=False), flush=True)
                done.add(tag)
    assert done == expected


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=DEPTHS)
    p.add_argument("params", type=Path, help="Local OCDBT parameter directory")
    p.add_argument("--layers", type=int, nargs="+", help="Zero-based layer indices")
    p.add_argument("--roles", choices=ROLES, nargs="+")
    p.add_argument(
        "--counts-only", action="store_true", help="Skip candidate initial directions"
    )
    p.add_argument(
        "--scales",
        action="store_true",
        help="Also check scales against the installed ngemma package",
    )
    check(p.parse_args())
