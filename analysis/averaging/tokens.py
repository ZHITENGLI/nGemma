"""Rebuild the Gemma 4 token plots from existing local files. No network calls.

Use one or more --model NAME TABLE TOKENIZER arguments. TABLE may be an FP32
.npy or the OCDBT directory. Pass the first gzipped English C4 training shard.
No weight, token ID list, document or per-token cache is written to disk.
"""
import argparse
from collections import defaultdict
import gzip
import itertools
import json
import math
from pathlib import Path
import re

import numpy as np


# Bucket labels are lower edges. The first bin requires a positive count.
EDGES = (0, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, 3000)
BIG = ("26B-A4B", "31B")
MARKERS = (
    "Water",
    "▁the",
    "▁water",
    "▁Water",
    "water",
    "▁power",
    "▁off",
    "▁out",
    "▁well",
    "▁value",
    "▁over",
    "▁end",
    "▁year",
    "▁where",
    "▁photo",
    "▁computer",
    "▁tea",
    "▁John",
    "▁network",
    "▁London",
    "▁data",
    "▁market",
    "▁dog",
    "▁book",
    "▁world",
    "▁people",
    "▁English",
)


def occurrences(documents, size):
    """Count token occurrences and documents containing each token."""
    tf = np.zeros(size, dtype=np.int64)
    df = np.zeros_like(tf)
    n_documents = 0
    for tokens in documents:
        ids = np.asarray(tokens, dtype=np.int64)
        if ids.size and (ids.min() < 0 or ids.max() >= size):
            raise ValueError("A token ID is outside the embedding table")
        i, counts = np.unique(ids, return_counts=True)
        tf[i] += counts
        df[i] += 1
        n_documents += 1
    return tf, df, n_documents


def tokenize(path, tokenizer):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer))
    if tok.truncation or tok.padding:
        raise ValueError("Expected an unpadded tokenizer with no truncation")
    with gzip.open(path, "rb") as f:
        while lines := list(itertools.islice(f, 192)):
            docs = [json.loads(line)["text"] for line in lines]
            for item in tok.encode_batch_fast(docs, add_special_tokens=False):
                yield item.ids


def degrees(x):
    return np.degrees(np.arccos(np.clip(x, -1.0, 1.0)))


def median(x):
    return float(np.median(x))


def histogram(x):
    """Lossless run counts at display precision. Compute ranks before rounding."""
    rounded = np.rint(100 * x).astype(np.int64)
    low = int(rounded.min())
    return [low, np.bincount(rounded - low).tolist()]


def describe(angle, deficit, ids, merge):
    if not len(ids):
        return dict(n=0)
    a, d = angle[ids], deficit[ids]
    out = dict(n=len(ids), angle=median(a), d_ppm=1e6 * median(d))
    if merge:
        if (d < 0).any() or (d >= 1).any():
            raise ValueError("Expected ordinary unit-target FP32 Base embeddings")
        for k in (2, 4):
            # Triangle inequality for the sum of the other k-1 input vectors.
            beta = degrees((1 - k * d / 2) / np.sqrt(1 - d))
            out["bounds" + str(k)] = [
                median(np.maximum(a - beta, 0)),
                median(np.minimum(a + beta, 180)),
            ]
    return out


def features(model, raw, names, tf, df, nd, width):
    # Columns 0–6 in rescan.ROLES are sufficient for these plots.
    ids = np.array(sorted(names), dtype=np.int64)
    if not np.isfinite(raw[ids, :7]).all() or tf.sum() == 0:
        raise ValueError("Non-finite observations or empty corpus")
    alpha, ctrl = degrees(raw[:, 1]), degrees(raw[:, 4])
    d = raw[:, 0]
    seen = tf > 0
    selected = raw[:, 2] > 5 / math.sqrt(width / 2)
    rows = ids[selected[ids]]
    order = ids[np.argsort(-alpha[ids], kind="stable")]
    ranks = np.zeros(len(tf), dtype=np.int64)
    ranks[order] = np.arange(1, len(ids) + 1)
    marks = {
        names[i]: [int(ranks[i]), float(alpha[i]), int(tf[i]), int(df[i]), float(1e6 * d[i])]
        for i in ids
        if names[i] in MARKERS
    }
    a = alpha[ids]
    out = dict(
        n=len(ids),
        width=width,
        tokens=int(tf.sum()),
        docs=nd,
        seen=int(seen[ids].sum()),
        bins=histogram(a),
        control_bins=histogram(ctrl[ids]),
        median=median(a),
        marks=marks,
        central3=int((abs(a - 90) <= 3).sum()),
        lt80=int((a < 80).sum()),
        ctrl_lt80=int((ctrl[ids] < 80).sum()),
        lt70=int((a < 70).sum()),
        common_lt70=int(((a < 70) & (tf[ids] >= 10000)).sum()),
        d_ppm=float(np.mean(d[ids]) * 1e6),
        max_abs_d_ppm=float(np.max(abs(d[ids])) * 1e6),
        selected=len(rows),
        held_positive=int((raw[rows, 3] > 0).sum()),
        ctrl_positive=int((raw[rows, 5] > 0).sum()),
    )
    f = tf * (1.0e6 / tf.sum())
    english = np.array([i for i in ids if re.fullmatch("▁[a-z]+", names[i])], dtype=int)
    for key, vocab in [("all", ids), ("space", english)]:
        use = vocab[seen[vocab]]
        out[key] = []
        for lo, hi in zip(EDGES, EDGES[1:] + (math.inf,)):
            keep = use[(f[use] >= lo) & (f[use] < hi)]
            out[key].append(describe(alpha, d, keep, model in BIG))
        assert sum(row["n"] for row in out[key]) == len(use)
    return out, dict(alpha=alpha, deficit=d, selected=selected)


def greedy(candidates):
    used = set()
    pairs = []
    for _, _, i, j in sorted(candidates):
        if i in used or j in used:
            continue
        pairs.append((i, j))
        used.update((i, j))
    return np.asarray(pairs, dtype=np.int64).reshape((-1, 2)).T


def pair_ids(names, tf, df, min_count=100, breadth=False):
    """Match without reference to model geometry. In the breadth test x has larger df."""
    groups = defaultdict(list)
    for i, token in names.items():
        if tf[i] >= min_count and re.fullmatch("▁[a-z]{3,12}", token):
            groups[(i // 4096, len(token))].append(i)
    matched = []
    for group in groups.values():
        group.sort(key=lambda i: (tf[i], i))
        candidates = []
        for pos, i in enumerate(group):
            for j in group[pos + 1 :]:
                if 10 * tf[j] > 11 * tf[i]:
                    break
                if breadth and 4 * max(df[i], df[j]) < 5 * min(df[i], df[j]):
                    continue
                candidates.append((tf[j] / tf[i], abs(j - i), i, j))
        x, y = greedy(candidates)
        matched.extend(zip(x, y))
    x, y = np.asarray(matched, dtype=np.int64).reshape((-1, 2)).T
    if breadth:
        flip = df[x] < df[y]
        x[flip], y[flip] = y[flip].copy(), x[flip].copy()
    return x, y


def selected_pairs(names, tf, selected):
    """For one selected token, find one unselected match with similar counts."""
    groups = defaultdict(list)
    for i, word in names.items():
        if tf[i] >= 100 and re.fullmatch("▁[a-z]{3,12}", word):
            groups[len(word)].append(i)
    candidates = []
    for group in groups.values():
        ix = np.asarray(group)
        other = ix[~selected[ix]]
        for i in ix[selected[ix]]:
            keep = (
                (abs(other - i) <= 4096)
                & (4 * tf[other] <= 5 * tf[i])
                & (5 * tf[other] >= 4 * tf[i])
            )
            for j in other[keep]:
                candidates.append((max(tf[i], tf[j]) / min(tf[i], tf[j]), abs(i - j), i, j))
    return greedy(candidates)


def compare(names, tf, df, a, b):
    """Return integer counts, never the matched token IDs."""

    def outcome(x, y, src, dst):
        if len(np.unique(np.r_[x, y])) != 2 * len(x):
            raise ValueError("Token reuse within a match")
        out = dict(n=len(x), more_common=int((tf[x] > tf[y]).sum()))
        diff = {}
        for label, z in [("a", src), ("b", dst)]:
            for key in ("alpha", "deficit"):
                delta = z[key][x] - z[key][y]
                diff[label, key] = delta
                out[label + "_" + key] = int((delta < 0).sum())
        for key in ("alpha", "deficit"):
            for other in ("alpha", "deficit"):
                out[key + "_to_" + other] = int((diff["a", key] * diff["b", other] > 0).sum())
        return out

    out = {}
    for tag, n, breadth in [("matched", 100, False), ("breadth", 1000, True)]:
        x, y = pair_ids(names, tf, df, n, breadth)
        out[tag] = outcome(x, y, a, b)
        if breadth:
            same_or_less = tf[x] <= tf[y]
            out["breadth_no_tf_advantage"] = outcome(x[same_or_less], y[same_or_less], a, b)
    for key, src, dst in [("forward", a, b), ("reverse", b, a)]:
        sel = src["selected"]
        evens = np.array([i for i in names if i % 2 == 0 and i + 1 in names], dtype=int)
        p = evens[sel[evens] ^ sel[evens + 1]]
        x = np.where(sel[p], p, p + 1)
        out[key + "_adjacent"] = outcome(x, x ^ 1, src, dst)
        x, y = selected_pairs(names, tf, sel)
        out[key] = outcome(x, y, src, dst)
    return out


def main():
    import hashlib
    import rescan
    from replay import WIDTH

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model",
        nargs=3,
        action="append",
        required=True,
        metavar=("NAME", "TABLE", "TOKENIZER"),
    )
    p.add_argument("--c4", required=True, type=Path)
    p.add_argument(
        "--validation",
        type=Path,
        help="Optional C4 validation shard to check document ordering",
    )
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    if args.out.exists():
        p.error("Please use a new output file")
    rescan.test_stream()
    tables = rescan.normal_tables()
    counts, metrics, rows, paths = {}, {}, {}, {}
    for name, table, tok in args.model:
        if name not in WIDTH or name in metrics:
            p.error("Unknown or repeated model. Choose from " + ", ".join(WIDTH))
        tok = Path(tok)
        paths[name] = tok
        key = hashlib.sha256(tok.read_bytes()).hexdigest()
        names = rescan.tokenizer(tok)
        if key not in counts:
            counts[key] = occurrences(tokenize(args.c4, tok), rescan.N)
        tf, df, n = counts[key]
        raw = rescan.collect(name, Path(table), tables)
        metrics[name], info = features(name, raw, names, tf, df, n, WIDTH[name])
        if name in BIG:
            rows[name] = (info, names, key)
        del raw
    result = dict(edges=EDGES, models=metrics)
    if all(k in rows for k in BIG):
        (a, names, key), (b, other, k) = [rows[m] for m in BIG]
        if names != other or not all(
            np.array_equal(x, y) for x, y in zip(counts[key], counts[k])
        ):
            raise ValueError("Cross-model matches require identical vocabularies and counts")
        tf, df, _ = counts[key]
        result["pairs"] = compare(names, tf, df, a, b)
        if args.validation:
            _, dev, _ = occurrences(tokenize(args.validation, paths["31B"]), len(tf))
            x, y = pair_ids(names, tf, df, 1000, True)
            print(
                "Same document ordering in validation:",
                int((dev[x] > dev[y]).sum()),
                "/",
                len(x),
            )
    elif args.validation:
        p.error("The validation check requires both 26B-A4B and 31B")
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
