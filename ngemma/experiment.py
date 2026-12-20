"""The article's main experiment. All inputs are uncorrected radii."""
from __future__ import annotations

import csv
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .gains import verify_gains
from .scales import SPECS, Scales, quantile

DATA = Path(__file__).with_name("data") / "projection-radii.csv"
BAND = 0.0005
COLUMNS = ("model", "layer", "projection", "radius")
GROUP = {
    "q": "qkv",
    "k": "qkv",
    "v": "qkv",
    "o": "o",
    "gate": "gate_up",
    "up": "gate_up",
    "down": "down",
    "ple": "ple",
    "expert_gate": "expert_gate_up",
    "expert_up": "expert_gate_up",
}


def read_csv(path=DATA):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError(f"Expected columns {COLUMNS}")
        for r in reader:
            yield r["model"], int(r["layer"]), r["projection"], float(r["radius"])


def inventory(g):
    """Expected physical projections, retaining stored K,V in shared layers."""
    counts = Counter()
    for i in range(g.n):
        for role in GROUP:
            if role == "ple" and g.stride != 5:
                continue
            if role.startswith("expert_") and g.stride != 7:
                continue
            if role == "v" and g.stride != 5 and (i + 1) % g.period == 0:
                # In these global layers K doubles as V.
                continue
            counts[i, role] = 128 if role.startswith("expert_") else 1
    return counts


def within(r):
    return int(np.count_nonzero(np.abs(np.asarray(r) - 1) <= BAND))


def comparison(raw, corrected):
    return dict(total=len(raw), before=within(raw), after=within(corrected))


def summarize(rows, g):
    """Check multiplicity before taking a median at each scalar position."""
    actual = Counter((i, role) for i, role, _ in rows)
    if actual != inventory(g):
        raise ValueError(f"Incomplete or inconsistent matrix inventory for {g.name}")

    groups = defaultdict(list)
    raw, scaled, active = [], [], []
    for layer, role, r in rows:
        if not np.isfinite(r) or r <= 0:
            raise ValueError("Radii must be positive and finite")
        t = g.slots(layer)[GROUP[role]]
        groups[t].append(r)
        raw.append(r)
        scaled.append(r / float(g.s[t]))
        active.append(role not in ("k", "v") or g.source[layer] == layer)
    medians = {t: statistics.median(groups[t]) for t in sorted(groups)}
    idx = list(medians)
    before = np.array(list(medians.values()))
    after = before / g.s[idx]
    stats = dict(
        groups=comparison(before, after),
        closer=int(np.sum(np.abs(after - 1) < np.abs(before - 1))),
        mean_abs_before_ppm=float(1e6 * np.mean(np.abs(before - 1))),
        mean_abs_after_ppm=float(1e6 * np.mean(np.abs(after - 1))),
        matrices=comparison(raw, scaled),
        active=comparison(np.asarray(raw)[active], np.asarray(scaled)[active]),
        median_ppm=float(1e6 * np.median(after - 1)),
        max_abs_matrix_ppm=float(1e6 * np.max(np.abs(np.asarray(scaled) - 1))),
        std_ppm=float(1e6 * np.std(after)),
    )
    return stats, medians


def alignment(medians):
    """Same layer/name vs same global index on precisely the same anchors."""
    result = {}
    for names in (("E4B", "31B"), tuple(SPECS)):
        by_name, by_index = [], []
        # E4B uses five positions per layer. PLE has no 31B counterpart.
        for i in range(1, min(SPECS[name][0] for name in names)):
            for j in range(4):
                t = 5 * i + j
                if not all(t in medians[name] for name in names):
                    continue  # exclude 26B vector positions in both comparisons

                def position(name):
                    stride = SPECS[name][2]
                    # Use the shared MLP for the same-name 26B comparison.
                    return stride * i + ((0, 1, 6, 5)[j] if stride == 7 else j)

                by_name.append(np.ptp([medians[n][position(n)] for n in names]))
                by_index.append(np.ptp([medians[n][t] for n in names]))
        result["pair" if len(names) == 2 else "all_five"] = dict(
            total=len(by_name),
            by_name=int(np.count_nonzero(np.array(by_name) <= BAND)),
            by_index=int(np.count_nonzero(np.array(by_index) <= BAND)),
            median_gap_by_name=float(np.median(by_name)),
            median_gap_by_index=float(np.median(by_index)),
        )
    return result


def reproduce(path=DATA, seed=42, required=tuple(SPECS)):
    """Analyze a whole family or a single independent checkpoint measurement."""
    series = defaultdict(list)
    for name, i, role, r in read_csv(path):
        if name not in SPECS:
            raise ValueError(f"Unknown model {name}")
        series[name].append((i, role, r))
    if not series or (required is not None and set(series) != set(required)):
        raise ValueError("Unexpected set of models")

    results, medians = {}, {}
    for name in SPECS:
        if name in series:
            g = Scales(name, seed)
            results[name], medians[name] = summarize(series[name], g)
    totals = {
        item: {
            col: sum(s[item][col] for s in results.values())
            for col in ("total", "before", "after")
        }
        for item in ("groups", "matrices", "active")
    }
    report = dict(seed=seed, band=BAND, models=results, totals=totals)
    report["closer"] = sum(s["closer"] for s in results.values())
    if set(results) == set(SPECS):
        report["alignment"] = alignment(medians)
    if path == DATA:
        report["archived_gain_digests"] = verify_gains(seed)
    if "E4B" in results:
        g = Scales("E4B", seed)
        r = np.array(list(medians["E4B"].values()))
        linear = 0.95 + 0.10 * g.u.astype("f8")
        analytic = np.array([quantile(u) for u in g.u])
        report["E4B_median_absolute_error_ppm"] = {
            label: float(np.median(np.abs(r - pred)) * 1e6)
            for label, pred in (("linear", linear), ("quantile", analytic), ("calibrated", g.s))
        }
    return report


def table(report):
    header = f"Seed {report['seed']}    |r − 1| ≤ {report['band']:.2%}    (before → after)"

    def line(name, stats):
        def col(k):
            s = stats[k]
            return f"{s['before']:>3} → {s['after']:>4} / {s['total']:<4}"

        return f"{name:<10} {col('groups')}   {col('matrices')}".rstrip()

    out = [header, "", "Model      Projection groups   Matrices"]
    out += [line(model, stats) for model, stats in report["models"].items()]
    out += [line("Total", report["totals"]), ""]
    s = report["totals"]["active"]
    out.append(f"Active matrices after correction    {s['after']} / {s['total']}")
    out.append(
        f"Groups closer to unit radius        {report['closer']} / {report['totals']['groups']['total']}"
    )
    if "archived_gain_digests" in report:
        digests = report["archived_gain_digests"]
        out.append(
            f"Matching BF16 gain digests          {sum(digests.values())} / {len(digests)} models"
        )
    if "alignment" in report:
        out.append("")
        out.append("Measured radii only      Layer + name   Global index")
        for k, label in (("pair", "E4B vs 31B"), ("all_five", "All five models")):
            s = report["alignment"][k]
            out.append(
                f"{label:<24} {s['by_name']:>3} / {s['total']:<3}       {s['by_index']:>3} / {s['total']}"
            )
    return "\n".join(out)
