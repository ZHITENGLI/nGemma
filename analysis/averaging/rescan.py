"""Optional full-vocabulary check using local Base FP32 weights and tokenizers.

The standard offline article needs none of these inputs. To check the token
measurements from source, supply two .npy tables, or two local Orbax OCDBT
roots containing embedder.input_embedding/.zarray, plus tokenizer.json files.
Reads in 256-row blocks. Prints aggregate diagnostics. Never writes weights.
"""
import argparse
import json
import math
import statistics
import unicodedata
from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path

import numpy as np
from replay import embedding_key, threefry, WIDTH

N, BATCH = 262144, 256
MODELS = ("26B-A4B", "31B")
IDS = (1024, 1345, 1813, 2066)
ROLES = ("d", "cos42", "even", "odd", "cos43", "odd43", "swapped", "truncated_odd")


def tokenizer(path):
    data = json.loads(path.read_bytes())
    vocab = data["model"]["vocab"]
    if isinstance(vocab, list):
        vocab = {x[0]: i for i, x in enumerate(vocab)}
    vocab.update({x["content"]: x["id"] for x in data["added_tokens"]})
    special = {x["id"] for x in data["added_tokens"] if x["special"]}
    names = {
        i: s
        for s, i in vocab.items()
        if 0 <= i < N
        and i not in special
        and s
        and not (s.startswith("<") and "unused" in s.lower())
    }
    assert len(names) == 255893
    return names


def normal_tables():
    dist = statistics.NormalDist()
    size = 1 << 23
    lo = dist.cdf(-2.0)

    def table(tail):
        step = (1 - 2 * tail) / size
        return np.fromiter(
            (dist.inv_cdf(tail + (k + 0.5) * step) for k in range(size)), "f8", count=size
        )

    return table(0.0), table(lo)


def random_bins(seed, start, n, *, key=None):
    """Vectorized Threefry for an embedding or an explicitly keyed matrix."""
    assert 0 <= start < start + n < 2 ** 32
    a, b = embedding_key(seed) if key is None else key
    keys = (a, b, a ^ b ^ 0x1BD11BDA)
    u = np.full(n, a, dtype="u4")
    v = np.arange(start, start + n, dtype="u4")
    v += b
    for r in range(20):
        shift = (13, 15, 26, 6, 17, 29, 16, 24)[r % 8]
        u += v
        v = ((v << shift) | (v >> (32 - shift))) ^ u
        if r % 4 == 3:
            j = r // 4 + 1
            u += keys[j % 3]
            v += (keys[(j + 1) % 3] + j) & 0xFFFFFFFF
    return (u ^ v) >> 9


def test_stream():
    for seed in (42, 43):
        for start in (0, 1813 * 5376, N * 5376 - 1024):
            key = embedding_key(seed)
            ref = [threefry(key, 0, i) for i in range(start, start + 1024)]
            assert np.array_equal(
                random_bins(seed, start, len(ref)), [(a ^ b) >> 9 for a, b in ref]
            )


def dot(x, y):
    return np.einsum("ij,ij->i", x, y, dtype="f8")


def cosine(x, y):
    return dot(x, y) / np.sqrt(dot(x, x) * dot(y, y))


def measure_block(model, offset, block, tables):
    h = WIDTH[model]
    assert block.dtype == np.dtype("<f4") and block.shape == (BATCH, h)
    normal, trunc = tables
    y = block.astype("f8")
    bins = random_bins(42, offset * h, y.size).reshape(y.shape)
    x = normal[bins]
    ctrl = normal[random_bins(43, offset * h, y.size).reshape(y.shape)]
    odd_y = y[:, 1::2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.stack(
            (
                1.0 - dot(y, y),
                cosine(x, y),
                cosine(x[:, ::2], y[:, ::2]),
                cosine(x[:, 1::2], odd_y),
                cosine(ctrl, y),
                cosine(ctrl[:, 1::2], odd_y),
                cosine(x, y[np.arange(BATCH) ^ 1]),
                cosine(trunc[bins[:, 1::2]], odd_y),
            ),
            axis=1,
        )


ROLE = "embedder.input_embedding"


class RangeReader:
    def __init__(self, kv, key):
        self.kv = kv
        self.key = key
        self.pos = 0
        self.done = False

    def read(self, n):
        if self.done:
            return b""
        assert 0 < n <= 8388608
        try:
            r = self.kv.read(self.key, byte_range=slice(self.pos, self.pos + n)).result().value
        except (ValueError, IndexError) as e:
            if "range" not in str(e).lower():
                raise
            r = self.kv.read(self.key, byte_range=slice(self.pos, None)).result().value
            assert len(r) <= n
            self.done = True
        self.pos += len(r)
        if len(r) < n:
            self.done = True
        return r


def blocks(m, path):
    if path.is_file():
        a = np.load(path, allow_pickle=False, mmap_mode="r")
        assert a.shape == (N, WIDTH[m]) and a.dtype == np.dtype("<f4")
        for start in range(0, N, BATCH):
            yield start, a[start : start + BATCH]
        return
    if not path.is_dir():
        raise ValueError("Expected a local .npy table or an Orbax parameter directory")
    import tensorstore as ts
    import zstandard as zstd

    ctx = ts.Context(
        {
            "file_io_concurrency": {"limit": 1},
            "data_copy_concurrency": {"limit": 1},
            "cache_pool": {"total_bytes_limit": 4194304},
        }
    )
    spec = dict(driver="ocdbt", base=path.resolve().as_uri() + "/")
    kv = ts.KvStore.open(spec, context=ctx).result()
    z = json.loads(kv[ROLE + "/.zarray"])
    n, h = z["shape"]
    chunk, width = z["chunks"]
    assert h == WIDTH[m] and n == 262144 and width == h and n % chunk == 0 and chunk % 256 == 0
    assert z["dtype"] == "<f4" and z["order"] == "C" and z["compressor"]["id"] == "zstd"
    a = np.empty((256, h), dtype="<f4")
    for j in range(n // chunk):
        reader = RangeReader(kv, ROLE + "/" + str(j) + ".0")
        with zstd.ZstdDecompressor(max_window_size=33554432).stream_reader(
            reader, read_size=8388608, closefd=False
        ) as fp:
            for k in range(0, chunk, 256):
                assert fp.readinto(memoryview(a).cast("B")) == a.nbytes
                yield j * chunk + k, a
            assert fp.read(1) == b""


def collect(model, source, tables):
    z = np.empty((N, len(ROLES)), dtype="f8")
    pos = 0
    for start, batch in blocks(model, source):
        assert start == pos
        z[start : start + BATCH] = measure_block(model, start, batch, tables)
        pos += len(batch)
    assert pos == N
    return z


def masks(names):
    good = np.zeros(N, dtype=bool)
    good[list(names)] = True
    return good


def aggregate(model, raw, names):
    h = WIDTH[model]
    valid = masks(names)
    d, cos, even, odd, alt, alt_odd, perm, cut = raw.T
    assert np.isfinite(raw[valid]).all() and min(d[valid]) > 0
    chosen = valid & (even > 5.0 / math.sqrt(h / 2))

    def median_deg(column):
        return float(np.median(np.degrees(np.arccos(column[valid]))))

    alpha = np.arccos(cos[chosen])
    delta = d[chosen]
    cap = np.arccos((1 - 2 * delta) / np.sqrt(1 - delta))
    return dict(
        rows=int(valid.sum()),
        d_ppm=float(d[valid].mean() * 1e6),
        even_screen_n=int(chosen.sum()),
        odd_positive=int((odd[chosen] > 0).sum()),
        odd_control_positive=int((alt_odd[chosen] > 0).sum()),
        odd_normal_wins=int((odd[chosen] > cut[chosen]).sum()),
        median_turn=median_deg(cos),
        median_swapped=median_deg(perm),
        median_seed43=median_deg(alt),
        four_below90=int((alpha + cap < math.pi / 2).sum()),
        four_upper_max=float(np.degrees(alpha + cap).max()),
        examples=[
            dict(
                id=i,
                token=names[i],
                squared_norm=float(1.0 - d[i]),
                cosine=float(cos[i]),
                seed43_cosine=float(alt[i]),
            )
            for i in IDS
        ],
    )


def shape_matched(names, selected):
    def shape(i):
        labels = []
        for c in names[i]:
            category = unicodedata.category(c)
            labels.append(category if category[0] in "LNM" else (category, c))
        return tuple(labels)

    pool = defaultdict(list)
    for i in sorted(names):
        if not selected[i]:
            pool[shape(i)].append(i)
    possible = []
    for i in map(int, np.flatnonzero(selected)):
        group = pool[shape(i)]
        left, right = bisect_left(group, i - 256), bisect_right(group, i + 256)
        possible.extend((abs(i - j), i, j) for j in group[left:right])
    accepted = []
    taken = set()
    for _, i, j in sorted(possible):
        if i not in taken and j not in taken:
            accepted.append((i, j))
            taken.update((i, j))
    return np.asarray(accepted, dtype="i8").T


def paired(names, source, src, dst):
    valid = masks(names)
    selected = valid & (src[:, 2] > 5.0 / math.sqrt(WIDTH[source] / 2))
    first = np.flatnonzero(valid[::2] & valid[1::2]) * 2
    second = first + 1

    def compare(x, y):
        a, b = dst[x], dst[y]
        closer = a[:, 1] > b[:, 1]
        shorter_gap = a[:, 0] < b[:, 0]
        return dict(
            n=len(x),
            net=int(closer.sum()),
            smaller_d=int(shorter_gap.sum()),
            odd=int((a[:, 3] > b[:, 3]).sum()),
            ctrl=int((a[:, 4] > b[:, 4]).sum()),
            swapped=int((a[:, 6] > b[:, 6]).sum()),
            both=int((closer & shorter_gap).sum()),
        )

    only_one = selected[first] ^ selected[second]
    picked = np.where(selected[first], first, second)[only_one]
    small = np.where(src[first, 0] < src[second, 0], first, second)
    return dict(
        neighbor=compare(picked, picked ^ 1),
        same_shape=compare(*shape_matched(names, selected)),
        inverse=dict(all=compare(small, small ^ 1)),
    )


def verify(actual, reference):
    """Verify every recomputed field against the bundled aggregate inputs."""
    if isinstance(actual, dict):
        for k, v in actual.items():
            verify(v, reference[k])
    elif isinstance(actual, list):
        assert len(actual) == len(reference)
        for x, y in zip(actual, reference):
            verify(x, y)
    elif isinstance(actual, float):
        assert math.isclose(actual, reference, rel_tol=1.0e-10, abs_tol=1.0e-9), (
            actual,
            reference,
        )
    else:
        assert actual == reference, (actual, reference)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("table26", "table31", "tokenizer26", "tokenizer31"):
        parser.add_argument("--" + key, required=True, type=Path)
    a = parser.parse_args()
    names = tokenizer(a.tokenizer26)
    assert names == tokenizer(a.tokenizer31)
    test_stream()
    tables = normal_tables()
    x, y = MODELS
    left = collect(x, a.table26, tables)
    right = collect(y, a.table31, tables)
    found = {x: aggregate(x, left, names), y: aggregate(y, right, names)}
    found[x]["paired_tokens"] = paired(names, x, left, right)
    found[y]["paired_tokens"] = paired(names, y, right, left)
    expected = json.loads(Path(__file__).with_name("angle-inputs.json").read_text())
    verify(found, expected)
    print(json.dumps(found, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    run()
