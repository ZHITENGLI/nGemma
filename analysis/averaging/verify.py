"""Independent checks against the displayed numbers, using only Python's standard library."""
import csv
import json
import math
import re
from pathlib import Path
from statistics import median
import sys
from html import unescape

base = Path(__file__).resolve().parent
orig = json.loads((base / "inputs.json").read_text())
computed = json.loads((base / "summary.json").read_text())
data = json.loads((base / "charts.json").read_text())
if not __debug__:
    raise RuntimeError("Run the checks without Python's -O flag")
csv_rows = list(csv.DictReader((base / "predictions.csv").read_text().splitlines()))
lookup = {(r["model"], int(r["layer"]), r["projection"]): r for r in csv_rows}
assert len(csv_rows) == len(lookup) == 615


def integral(r):
    return sum((3 * (e + o) - 4 * e) / (e + o) for e, o in r["counts"][:25]) / 2000.0


anchors = [r for r in orig["dense"] if r["model"] == "26B-A4B"]
target = [r for r in orig["dense"] if r["model"] == "31B"]
assert len(anchors) == 205 and len(target) == 410
factor = sum(r["measured"] for r in anchors) / sum(integral(r) ** 2 for r in anchors)
assert abs(factor - computed["coefficient"]) < 1.0e-10
errs = []
points = {(i, r): (d, p, curve) for i, r, d, p, curve in data["points"]}
assert len(points) == 410
for r in orig["dense"]:
    key = (r["model"], r["layer"], r["role"])
    y = lookup[key]
    obs = r["measured"] * 1.0e6
    pred = factor * 1.0e6 * integral(r) ** 2
    assert math.isclose(obs, float(y["measured_ppm"]), rel_tol=1.0e-12)
    assert math.isclose(pred, float(y["predicted_ppm"]), rel_tol=1.0e-12)
    if key[0] == "31B":
        d, p, curve = points[key[1:]]
        assert math.isclose(obs, d, rel_tol=1.0e-12)
        assert math.isclose(pred, p, rel_tol=1.0e-12)
        assert curve == [round(e / (e + o) * 10000) for e, o in r["counts"]]
        errs.append(abs(pred - obs) / obs)
assert abs(median(errs) - computed["31B"]["readout"]["median_relative"]) < 1.0e-12


def percent(x, nd=2):
    return str(round(x * 100, nd)) + "%"


large = computed["31B"]
low = [computed[m]["vocab_range"] for m in ["E2B", "E4B"]]
high = [computed[m]["vocab_range"] for m in ["26B-A4B", "31B"]]
assert max(x[1] for x in low) < min(x[0] for x in high)
for (model, pct, d, hist) in data["vocab"]:
    t = orig["vocabulary"][model]
    assert pct == round(t["even"] / t["n"] * 100, 5)
    assert d == round(t["d_ppm"], 4)
    assert hist == t["hist_p"][70:180] and sum(hist) == 255893
assert orig["experts"]["positive"] == orig["experts"]["projections"] == 11520
assert all(z["measured"] > 0 for z in orig["dense"])
checks = [
    "12,135",
    "615",
    "11,520",
    "205",
    "410",
    "255,893",
    "297",
    percent(max(x[1] for x in low)),
    percent(min(x[0] for x in high)),
    percent(large["dense_even"], 3),
    percent(computed["26B-A4B"]["dense_even"], 3),
    f"{factor:.2f}",
    percent(median(errs)),
    *[percent(t["even"] / t["n"]) for t in orig["order"]],
    *[f"{t['mean_d_ppm']:.3f}" for t in orig["order"][:2]],
    *[
        f"{v:.3f}".replace("-", "−")
        for v in (
            large["near_rho"],
            large["far_rho"],
            large["rho_residuals"]["near"],
            large["rho_residuals"]["far"],
        )
    ],
    *[f"{v:.0f} ppm" for v in points[59, "gate"][:2]],
    f"{large['vocab_d_ppm']:.2f} ppm",
    percent(large["distance_over_R"] / 2),
    percent(large["distance_over_R"]),
    f"{large['angle_degrees']:.2f}°",
]
checks.append(f"{abs(orig['order'][0]['mean_d_ppm']-orig['order'][1]['mean_d_ppm']):.5f} ppm")
# Check geometry using the cosine law and constructed extremizers.
def near(a, b, tol=2.0e-10):
    assert abs(float(a) - float(b)) < tol, (a, b)


def geometry(d):
    theta = math.acos(1.0 - 2.0 * d)
    distance = math.hypot(1 - math.cos(theta), math.sin(theta))
    return (100 * distance, math.degrees(theta))


for r in orig["dense"]:
    key = (r["model"], r["layer"], r["role"])
    dist, sep = geometry(r["measured"])
    near(dist, lookup[key]["pair_distance_pct"])
    near(sep, lookup[key]["pair_deg"])
for m, depth in [("26B-A4B", 30), ("31B", 60)]:
    A = computed[m]
    dist, sep = geometry(orig["vocabulary"][m]["d_ppm"] * 1e-6)
    near(dist, 100 * A["distance_over_R"])
    near(sep, A["angle_degrees"])
    checks.extend([f"{dist:.2f}%", f"{sep:.2f}°"])
    for combination in ("q_o", "gate_up"):
        pairs = data["layers"][m][combination]
        assert len(pairs) == depth
        gap = []
        a, b = combination.split("_")
        for i, (x, y) in enumerate(pairs):
            left = float(lookup[m, i, a]["pair_deg"])
            right = float(lookup[m, i, b]["pair_deg"])
            near(x, left, 5.01e-8)
            near(y, right, 5.01e-8)
            assert left > right
            gap.append(left - right)
        assert A[combination]["larger"] == A[combination]["n"] == depth
        near(median(gap), A[combination]["median_delta_deg"])

scalar = json.loads((base / "angle-inputs.json").read_text())
token_rows = list(csv.DictReader((base / "token-angles.csv").read_text().splitlines()))
assert len(token_rows) == 8
tokens = {(s["model"], int(s["id"])): s for s in token_rows}
assert len(tokens) == 8
for m, q in scalar.items():
    assert q["rows"] == 255893
    assert q["odd_positive"] == q["even_screen_n"] == q["four_below90"]
    assert 0 < q["four_upper_max"] < 90
    near(q["d_ppm"], orig["vocabulary"][m]["d_ppm"], 1e-7)
    near(q["median_turn"], data["turn"][m]["median"])
    checks.extend(
        [
            f"{q['median_turn']:.2f}°",
            f"{q['odd_positive']:,}",
            f"{q['odd_control_positive']:,}",
            f"{q['odd_normal_wins']/q['even_screen_n']:.1%}",
        ]
    )
    examples = data["turn"][m]["examples"]
    assert [s["id"] for s in examples] == [1024, 1345, 1813, 2066]
    for s, dot in zip(q["examples"], examples):
        item = tokens[m, s["id"]]
        assert dot["id"] == s["id"] and dot["word"] == s["token"] == item["token"]
        r = math.sqrt(s["squared_norm"])
        d = 1 - s["squared_norm"]
        alpha = math.atan2(math.sqrt(1 - s["cosine"] ** 2), s["cosine"])
        angle = math.degrees(alpha)
        near(angle, dot["net"])
        near(angle, item["net_deg"])
        near(math.degrees(math.acos(s["seed43_cosine"])), item["seed43_deg"])
        near(d * 1e6, item["d_ppm"])
        dist, sep = geometry(d)
        near(sep, dot["sep"])
        near(sep, item["pair_deg"])
        near(dist, dot["dist"])
        near(dist, item["pair_distance_pct"])
        for n, prefix in [(2, ""), (4, "four_")]:
            # M=(r,0). The extremum has n−1 identical unit contributors.
            ax = (n * n * r * r + 1 - (n - 1) ** 2) / (2 * n * r)
            ay = math.sqrt(1 - ax * ax)
            bx, by = (n * r - ax) / (n - 1), -ay / (n - 1)
            near(math.hypot(bx, by), 1)
            near((ax + (n - 1) * bx) / n, r)
            near((ay + (n - 1) * by) / n, 0)
            vals = [
                math.degrees(math.acos(math.cos(alpha) * ax + k * math.sin(alpha) * ay))
                for k in (1.0, -1.0)
            ]
            beta = sep / 2 if n == 2 else dot["beta4"]
            for label, val, derived in zip(["min", "max"], vals, [angle - beta, angle + beta]):
                near(val, item[prefix + "parent_" + label + "_deg"])
                near(val, derived)
            if m == "31B" and s["id"] == 1813:
                checks.extend(f"{a:.2f}°" for a in vals)
                if n == 2:
                    checks.extend([f"{angle:.2f}°", f"{sep:.2f}°", f"{beta:.2f}°"])
for m in ("26B-A4B", "31B"):
    t = scalar[m]["paired_tokens"]
    assert t["n"] == scalar[m]["even_screen_n"]
    assert t["shared"] == scalar["31B"]["paired_tokens"]["shared"]
    for section in ("neighbor", "same_shape"):
        v = t[section]
        assert v["counter_overlaps"] == 0
        assert 0 < v["n"] <= t["n"]
        assert v["max_id_gap"] <= (1 if section == "neighbor" else 256)
        assert v["both"] <= min(v["net"], v["smaller_d"])
        assert v["net"] + v["smaller_d"] - v["both"] <= v["n"]
    w = t["inverse"]["all"]
    for k in ["n", "net", "ctrl", "odd", "swapped", "smaller_d", "both"]:
        assert sum(v[k] for v in t["inverse"]["deciles"]) == w[k]
    assert w["n"] == t["num_pairs"] and w["counter_overlaps"] == 0
print("Verified conditional distances for 615 projections and 8 token examples.")

matrix = json.loads((base / "matrix-inputs.json").read_text())
angles_csv = list(csv.DictReader((base / "layer-angles.csv").read_text().splitlines()))
by_key = {(v["model"], int(v["layer"]), v["role"]): v for v in angles_csv}
assert len(angles_csv) == len(by_key) == 615 and set(by_key) == set(lookup)
assert sum(bool(v["init_to_release_deg"]) for v in angles_csv) == 328
for m, n, available, misses in (("26B-A4B", 30, 176, []), ("31B", 60, 152, [53])):
    heat = data["maps"][m]
    pair, init = heat["pair"], heat["initial"]
    evidence = {(z["layer"], z["role"]): z for z in matrix[m]}
    assert len(matrix[m]) == len(evidence) == available
    assert len(pair) == len(init) == 7
    for role in ("q", "k", "v", "o", "gate", "up", "down"):
        assert len(pair[role]) == len(init[role]) == n
        for i in range(n):
            tag = (m, i, role)
            if role == "v" and i % 6 == 5:
                assert tag not in by_key and init[role][i] is None and pair[role][i] is None
                continue
            near(pair[role][i], lookup[tag]["pair_deg"], 5.01e-8)
            if (i, role) not in evidence:
                assert init[role][i] is None and by_key[tag]["init_to_release_deg"] == ""
                continue
            z = evidence[i, role]
            near(math.degrees(math.acos(z["even_dot"] + z["odd_dot"])), init[role][i], 5.01e-8)
            near(z["deg"], by_key[tag]["init_to_release_deg"], 5.01e-8)
        first = [v for v in pair[role][: n // 3] if v is not None]
        last = [v for v in pair[role][-n // 3 :] if v is not None]
        assert median(first) > median(last)
    assert all(pair["k"][i] > pair["v"][i] for i in range(n) if i % 6 != 5)
    assert [i for i in range(5, n, 6) if pair["k"][i] >= min(pair["k"][i - 5 : i])] == misses
    if m == "31B":
        assert all(z is None for z in init["q"])
        assert all(z is None or i % 6 == 5 for i, z in enumerate(init["k"]))
        checks.extend([f"{median(pair['q'][:20]):.2f}°", f"{median(pair['q'][-20:]):.2f}°"])
    else:
        sliding = [i for i in range(n) if i % 6 != 5]
        both = [i for i in sliding if init["k"][i] is not None]
        assert len(both) == 23 and all(init["v"][i] < init["k"][i] for i in both)
        assert all(init["v"][i] < init["o"][i] for i in sliding)
        ks = [init["k"][i] for i in both]
        full = init["k"][5::6]
        examples = [init["k"][17], init["v"][18], init["k"][18]]
        checks.extend(f"{x:.2f}°" for x in [*examples, median(ks), median(full)])
        checks.extend(f"{math.cos(math.radians(x)):.2%}" for x in examples[1:])
vo = {
    (m, i)
    for m, i, r in by_key
    if r == "v"
    and by_key[m, i, r]["init_to_release_deg"]
    and by_key[m, i, "o"]["init_to_release_deg"]
}
assert len(vo) == 46
for field, n in [("init_to_release_deg", 46), ("swapped_deg", 22), ("pair_deg", 27)]:
    assert (
        sum(float(by_key[m, i, "v"][field]) < float(by_key[m, i, "o"][field]) for m, i in vo)
        == n
    )
checks.extend(["22/46", "27/46"])
assert data["zeroEdges"] == [max(x[1] for x in low), min(x[0] for x in high)]
print("Verified 328 candidate directions, 287 blanks, and the full-attention comparison.")

all_tokens = json.loads((base / "token-inputs.json").read_text())
frequency = list(csv.DictReader((base / "frequency.csv").read_text().splitlines()))
assert len(frequency) == 88
assert set(all_tokens["models"]) == {"E2B", "E4B", "26B-A4B", "31B"}
for m, record in all_tokens["models"].items():
    assert record["n"] == 255893 and record["seen"] == 165154
    assert (record["tokens"], record["docs"]) == (168426137, 356317)
    assert sum(z["n"] for z in record["all"]) == record["seen"]
    assert record["selected"] == record["held_positive"]
    assert record["ctrl_lt80"] == 0
    for hist in ("bins", "control_bins"):
        offset, counts = record[hist]
        assert sum(counts) == record["n"] and min(counts) >= 0
        if hist == "bins":
            for rank, theta, *_ in record["marks"].values():
                pos = round(theta * 100) - offset
                above = sum(counts[pos + 1 :])
                assert above < rank <= above + counts[pos]
            half = record["n"] // 2
            for pos, freq in enumerate(counts):
                if half < freq:
                    break
                half -= freq
            near((offset + pos) / 100, record["median"], 0.005001)
    for cohort in ("all", "space"):
        freq = [r for r in frequency if r["model"] == m and r["cohort"] == cohort]
        assert len(freq) == len(record[cohort]) == 11
        for row, orig_row in zip(freq, record[cohort]):
            assert int(row["types"]) == orig_row["n"]
            near(row["median_angle_deg"], orig_row["angle"])
            near(row["median_d_ppm"], orig_row["d_ppm"])
    near(record["d_ppm"], orig["vocabulary"][m]["d_ppm"], 1e-7)
    a, b = record["all"][8], record["all"][-1]
    assert (a["n"], b["n"]) == (180, 39)
    assert all_tokens["edges"][8] == 300 and all_tokens["edges"][-1] == 3000
    delta = b["angle"] - a["angle"]
    assert delta > 0
    near(delta, computed[m]["frequency"]["rebound_deg"])
    if m in scalar:
        assert record["selected"] == scalar[m]["even_screen_n"]
        assert record["ctrl_positive"] == scalar[m]["odd_control_positive"]
        near(record["median"], scalar[m]["median_turn"])
        assert b["d_ppm"] < a["d_ppm"]
        for k in ("bounds2", "bounds4"):
            margin = b[k][0] - a[k][1]
            assert 0 < margin < delta
        checks.append(f"{margin:.2f}°")
        checks.append(f"{record['lt80']:,}")
        for z in scalar[m]["examples"]:
            mark = record["marks"][z["token"]]
            near(mark[1], tokens[m, z["id"]]["net_deg"], 1e-7)
            near(mark[4], tokens[m, z["id"]]["d_ppm"], 1e-6)
        if m == "26B-A4B":
            assert (record["lt70"], record["common_lt70"]) == (63, 62)
            for z in (a, b):
                checks.extend([f"{z['angle']:.2f}°", f"{z['d_ppm']:.1f} ppm"])
        else:
            assert record["marks"]["▁water"][0] == record["n"] - 2
            checks.append(f"{record['central3']/record['n']:.1%}")
    else:
        assert record["max_abs_d_ppm"] < 0.4 and "bounds2" not in a
        checks.append(f"{delta:.2f}°")
    checks.extend([f"{record['tokens']:,}", f"{record['docs']:,}"])
for name, outcome in all_tokens["pairs"].items():
    n = outcome["n"]
    assert all(0 <= count <= n for count in outcome.values())
    if name in ("matched", "breadth", "forward", "forward_adjacent"):
        checks.append(f"{n:,}")
    if name == "breadth_no_tf_advantage":
        assert (n, outcome["a_deficit"], outcome["b_deficit"], outcome["more_common"]) == (
            837,
            605,
            675,
            0,
        )
        checks.extend(f"{outcome[k]/n:.1%}" for k in ("a_deficit", "b_deficit"))
    if name == "breadth":
        assert (n, outcome["a_deficit"], outcome["b_deficit"]) == (2165, 1554, 1743)
        checks.extend(
            f"{outcome[k]/n:.1%}" for k in ("a_deficit", "b_deficit", "a_alpha", "b_alpha")
        )
    if name == "matched":
        checks.extend(f"{outcome[k]/n:.1%}" for k in ("alpha_to_deficit", "deficit_to_deficit"))
    if name == "forward":
        checks.extend(f"{outcome[k]/n:.1%}" for k in ("b_deficit", "b_alpha"))
print("Verified four vocabulary distributions, control distributions, and 88 frequency bins.")
assert round(median(errs) * 100, 2) == 3.54
assert round(large["near_rho"], 3) == 0.991 and round(large["far_rho"], 3) == -0.067
print(
    "Verified all 410 predictions using 16,400 bin counts. Median relative error",
    percent(median(errs)),
)
if len(sys.argv) > 1:
    # Optional checks against a self-contained bilingual local preview.
    page = Path(sys.argv[1]).read_text(encoding="utf-8")
    assert not re.search(r"<(?:script|iframe|img)\b[^>]*\bsrc=", page, re.I)
    assert "const data = " + (base / "charts.json").read_text().strip() + ";" in page
    token_data = json.dumps(all_tokens, separators=(",", ":"), allow_nan=False)
    assert "const vocabMetrics = " + token_data + ";" in page
    docs = re.findall(r"<article\b[^>]*>(.*?)</article>", page, re.S)
    assert len(docs) == 2
    for lang, open_doc in zip(["en", "zh"], docs):
        prose = unescape(re.sub("<[^>]+>", "", open_doc))
        missing = [x for x in sorted(set(checks)) if x not in prose]
        assert not missing, (lang, missing)
        print(lang, len(set(checks)), "displayed measurements and counts checked")
