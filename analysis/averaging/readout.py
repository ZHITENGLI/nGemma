"""Rebuild the Gemma 4 averaging charts from integer bin counts. Python 3.9+, stdlib only."""
import csv
import json
import math
import statistics as st
from itertools import groupby
from profiles import summarize_layers, summarize_tokens
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "inputs.json").read_text())
TRAIN, TEST = "26B-A4B", "31B"
metrics = {}


def ranks(xs):
    out = [0.0] * len(xs)
    order = sorted(range(len(xs)), key=xs.__getitem__)
    cursor = 0
    for _, group in groupby(order, key=xs.__getitem__):
        ids = list(group)
        for i in ids:
            out[i] = cursor + (len(ids) + 1.0) / 2
        cursor += len(ids)
    return out


def spearman(xs, ys):
    x, y = ranks(xs), ranks(ys)
    a, b = st.mean(x), st.mean(y)
    return math.fsum((i - a) * (j - b) for i, j in zip(x, y)) / math.sqrt(
        math.fsum((i - a) ** 2 for i in x) * math.fsum((j - b) ** 2 for j in y)
    )


def features(row):
    assert len(row["counts"]) == 40
    p = [e / (e + o) for e, o in row["counts"]]
    dip = [0.75 - x for x in p]
    return dict(
        area=0.002 * math.fsum(dip[:25]), near=st.mean(dip[:10]), far=st.mean(dip[30:]), p=p
    )


def summary(actual, estimate):
    assert len(estimate) == len(actual) and min(actual) > 0
    error = [abs(y / x - 1.0) for x, y in zip(actual, estimate)]
    delta = [abs(y - x) for x, y in zip(actual, estimate)]
    avg = st.mean(actual)
    return dict(
        n=len(error),
        median_relative=st.median(error),
        p90_relative=st.quantiles(error, n=10, method="inclusive")[8],
        median_absolute_ppm=1.0e6 * st.median(delta),
        r2=1 - math.fsum(x * x for x in delta) / math.fsum((x - avg) ** 2 for x in actual),
        spearman=spearman(actual, estimate),
    )


def neighbors(r, rows):
    pairs = sorted(
        (q["layer"], q["measured"])
        for q in rows
        if q["role"] == r["role"] and q["layer"] != r["layer"]
    )
    at = r["layer"]
    low = [p for p in pairs if p[0] < at]
    high = [p for p in pairs if p[0] > at]
    if low and high:
        (x0, a), (x1, b) = low[-1], high[0]
        interp = a + (b - a) * (at - x0) / (x1 - x0)
    else:
        interp = min(pairs, key=lambda p: abs(p[0] - at))[1]
    x, y = map(st.mean, zip(*pairs))
    slope = math.fsum((u - x) * (v - y) for u, v in pairs) / math.fsum(
        (u - x) ** 2 for u, v in pairs
    )
    return [st.median(v for _, v in pairs), y + slope * (at - x), interp]


vocab = []
for model in ("E2B", "E4B", TRAIN, TEST):
    t = DATA["vocabulary"][model]
    assert sum(t["hist_p"]) == t["rows"] == 255893
    assert t["le625"] == (0 if model in (TRAIN, TEST) else t["rows"])
    ratio = t["even"] / t["n"]
    d = t["d_ppm"] / 1e6
    center = DATA["dense_center"][model]
    metrics[model] = dict(
        vocab_even=ratio,
        vocab_d_ppm=t["d_ppm"],
        vocab_range=[t["pct"][0], t["pct"][-1]],
        dense_even=center["even"] / center["n"],
    )
    if d > 0 and model in (TRAIN, TEST):
        metrics[model].update(
            distance_over_R=2 * math.sqrt(d),
            angle_degrees=math.degrees(2 * math.asin(math.sqrt(d))),
        )
    vocab.append([model, round(ratio * 100, 5), round(t["d_ppm"], 4), t["hist_p"][70:180]])

order = []
for t in DATA["order"]:
    assert t["n_units"] == 297
    order.append([t["even"] / t["n"], t["mean_d_ppm"]])
metrics["arithmetic_order"] = order
assert DATA["experts"]["projections"] == DATA["experts"]["positive"] == 11520
metrics["experts"] = DATA["experts"]


def residuals(group, values):
    # Remove additive layer and projection effects, including incomplete V layers.
    # Iterated demeaning gives the same residual as least squares on two sets of dummies.
    out = list(values)
    for _ in range(100):
        before = out.copy()
        for key in ("layer", "role"):
            cells = {}
            for row, x in zip(group, out):
                cells.setdefault(row[key], []).append(x)
            means = {k: st.mean(v) for k, v in cells.items()}
            out = [x - means[r[key]] for r, x in zip(group, out)]
        if max(abs(u - v) for u, v in zip(out, before)) < 1e-16:
            return out
    raise ValueError("Failed to converge")


rows = {}
for model, n in [(TRAIN, 205), (TEST, 410)]:
    group = [dict(r, **features(r)) for r in DATA["dense"] if r["model"] == model]
    assert len(group) == len(set((r["layer"], r["role"]) for r in group)) == n
    assert min(r["measured"] for r in group) > 0
    assert min(r["area"] for r in group) > 0
    rows[model] = group
calibration = rows[TRAIN]
k = math.fsum(r["measured"] for r in calibration) / math.fsum(
    r["area"] ** 2 for r in calibration
)
metrics["coefficient"] = k
projections = []
for model, group in rows.items():
    for r in group:
        r["predicted"] = k * r["area"] ** 2
        if model == TEST:
            projections.append(
                [
                    r["layer"],
                    r["role"],
                    r["measured"] * 1.0e6,
                    r["predicted"] * 1.0e6,
                    [round(v * 10000) for v in r["p"]],
                ]
            )
    ref = [r["measured"] for r in group]
    metrics[model].update(
        readout=summary(ref, [r["predicted"] for r in group]),
        near_rho=spearman(ref, [r["near"] for r in group]),
        far_rho=spearman(ref, [r["far"] for r in group]),
        range_ppm=[1e6 * min(ref), 1e6 * max(ref)],
    )
    metrics[model]["rho_residuals"] = {
        key: spearman(residuals(group, ref), residuals(group, [r[key] for r in group]))
        for key in ("near", "far", "predicted")
    }
    metrics[model]["by_role"] = {}
    for key in sorted({r["role"] for r in group}):
        sub = [r for r in group if r["role"] == key]
        metrics[model]["by_role"][key] = summary(
            [r["measured"] for r in sub], [r["predicted"] for r in sub]
        )
    if model == TEST:
        later = [r for r in group if r["layer"] >= 12]
        metrics[model]["excluding_first_twelve"] = summary(
            [r["measured"] for r in later], [r["predicted"] for r in later]
        )
        for name, baseline in zip(
            ("other_layers_median", "other_layers_line", "neighbor_interpolation"),
            zip(*(neighbors(r, group) for r in group)),
        ):
            metrics[model][name] = summary(ref, baseline)
    print(
        model, "readout", metrics[model]["readout"], "adjusted", metrics[model]["rho_residuals"]
    )
print("K", k, "Arithmetic control", order)
# Conditional geometry. All matrices are flattened before taking Frobenius angles.
def midpoint(squared_deficit):
    d = squared_deficit
    assert 0 < d < 1
    return 200 * math.sqrt(d), math.degrees(2 * math.asin(math.sqrt(d)))


def angular_summary(group):
    out = {}
    for role in sorted({r["role"] for r in group}):
        values = [midpoint(r["measured"]) for r in group if r["role"] == role]
        out[role] = dict(
            n=len(values),
            median_distance_pct=st.median(x for x, _ in values),
            median_pair_deg=st.median(x for _, x in values),
        )
    return out


layers = {}
for model, group in rows.items():
    metrics[model]["geometry_by_role"] = angular_summary(group)
    lookup = {(r["layer"], r["role"]): midpoint(r["measured"]) for r in group}
    nlayer = len({r["layer"] for r in group})
    layers[model] = {}
    for a, b in [("q", "o"), ("gate", "up")]:
        key = a + "_" + b
        both = [(lookup[i, a][1], lookup[i, b][1]) for i in range(nlayer)]
        gap = [x - y for x, y in both]
        metrics[model][key] = dict(
            n=nlayer,
            larger=sum(x > 0 for x in gap),
            median_delta_deg=st.median(gap),
            minimum_delta_deg=min(gap),
        )
        layers[model][key] = [[round(x, 7), round(y, 7)] for x, y in both]
    print(model, "same-layer angle gaps", metrics[model]["q_o"], metrics[model]["gate_up"])

angles = json.loads((HERE / "angle-inputs.json").read_text())
turn = {}
with (HERE / "token-angles.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "model",
            "token",
            "id",
            "d_ppm",
            "net_deg",
            "seed43_deg",
            "pair_distance_pct",
            "pair_deg",
            "parent_min_deg",
            "parent_max_deg",
            "four_parent_min_deg",
            "four_parent_max_deg",
        ]
    )
    for m in (TRAIN, TEST):
        s = angles[m]
        assert s["rows"] == 255893 and s["even_screen_n"] == s["odd_positive"]
        assert abs(s["d_ppm"] - metrics[m]["vocab_d_ppm"]) < 1.0e-7
        metrics[m]["turn"] = {k: v for k, v in s.items() if k != "examples"}
        turn[m] = dict(median=s["median_turn"], examples=[])
        for r in s["examples"]:
            d = 1 - r["squared_norm"]
            dist, sep = midpoint(d)
            alpha = math.degrees(math.acos(r["cosine"]))
            control = math.degrees(math.acos(r["seed43_cosine"]))
            low, high = alpha - sep / 2, alpha + sep / 2
            # With four equal inputs, the sum of the other three has norm at most 3R.
            beta4 = math.degrees(math.acos((1 - 2 * d) / math.sqrt(1 - d)))
            assert 0 < alpha - beta4 < low < alpha < high < alpha + beta4 < 180
            w.writerow(
                [
                    m,
                    r["token"],
                    r["id"],
                    d * 1e6,
                    alpha,
                    control,
                    dist,
                    sep,
                    low,
                    high,
                    alpha - beta4,
                    alpha + beta4,
                ]
            )
            turn[m]["examples"].append(
                dict(
                    word=r["token"],
                    id=r["id"],
                    net=alpha,
                    sep=sep,
                    dist=dist,
                    lo=low,
                    hi=high,
                    beta4=beta4,
                )
            )
    assert (
        [r["id"] for r in turn[TRAIN]["examples"]]
        == [r["id"] for r in turn[TEST]["examples"]]
        == [1024, 1345, 1813, 2066]
    )

with (HERE / "predictions.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "model",
            "layer",
            "projection",
            "area",
            "measured_ppm",
            "predicted_ppm",
            "absolute_relative_error",
            "near_dip",
            "far_dip",
            "pair_distance_pct",
            "pair_deg",
        ]
    )
    for group in rows.values():
        for r in group:
            w.writerow(
                [
                    r["model"],
                    r["layer"],
                    r["role"],
                    r["area"],
                    1.0e6 * r["measured"],
                    1.0e6 * r["predicted"],
                    abs(r["predicted"] / r["measured"] - 1),
                    r["near"],
                    r["far"],
                    *midpoint(r["measured"]),
                ]
            )
maps = summarize_layers(HERE, rows, metrics)
summarize_tokens(HERE, metrics)
(HERE / "summary.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
(HERE / "charts.json").write_text(
    json.dumps(
        dict(
            vocab=vocab,
            points=projections,
            layers=layers,
            turn=turn,
            maps=maps,
            zeroEdges=[
                max(metrics[m]["vocab_range"][1] for m in ("E2B", "E4B")),
                min(metrics[m]["vocab_range"][0] for m in (TRAIN, TEST)),
            ],
        ),
        separators=(",", ":"),
    )
    + "\n"
)
