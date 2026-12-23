"""Layer-by-module and frequency summaries. No model, corpus, or external package needed."""
import csv
import json
import math
from statistics import median

ROLES = ("q", "k", "v", "o", "gate", "up", "down")
DEPTHS = {"26B-A4B": 30, "31B": 60}


def layer_maps(rows, observed):
    """Return pair angles and initial-to-release angles. A missing estimate stays null."""
    profiles = {}
    for model, depth in DEPTHS.items():
        dense = {(m["layer"], m["role"]): m for m in rows[model]}
        usable = {(m["layer"], m["role"]): m for m in observed[model]}
        expected = {
            (i, role) for i in range(depth) for role in ROLES if role != "v" or i % 6 != 5
        }
        assert len(dense) == len(rows[model]) and set(dense) == expected
        assert len(usable) == len(observed[model]) and usable.keys() <= dense.keys()
        heat = {kind: {role: [None] * depth for role in ROLES} for kind in ("pair", "initial")}
        for (i, role), r in dense.items():
            d = r["measured"]
            assert 0 < d < 1
            heat["pair"][role][i] = round(math.degrees(2 * math.asin(math.sqrt(d))), 7)
            if (i, role) in usable:
                m = usable[i, role]
                same_d = 1 - m["ss"] * r["width"] / m["n"] / r["scale"] ** 2
                assert abs(same_d - d) < 2e-11
                cosine = m["even_dot"] + m["odd_dot"]
                assert abs(math.cos(math.radians(m["deg"])) - cosine) < 1e-10
                heat["initial"][role][i] = round(m["deg"], 7)
        profiles[model] = heat
    return profiles


def summarize_layers(root, rows, metrics):
    observed = json.loads((root / "matrix-inputs.json").read_text())
    charts = layer_maps(rows, observed)
    with (root / "layer-angles.csv").open("w", encoding="utf-8", newline="") as fp:
        out = csv.writer(fp)
        out.writerow(
            [
                "model",
                "layer",
                "attention",
                "role",
                "d_ppm",
                "pair_deg",
                "pair_distance_pct",
                "init_to_release_deg",
                "normal_deg",
                "swapped_deg",
                "n_elements",
            ]
        )
        for model, depth in DEPTHS.items():
            pairs = charts[model]["pair"]
            initial = charts[model]["initial"]
            data = {(m["layer"], m["role"]): m for m in observed[model]}
            assert len(data) == (176 if depth == 30 else 152)
            source = {(r["layer"], r["role"]): r for r in rows[model]}
            for i in range(depth):
                for role in ROLES:
                    if (i, role) not in source:
                        continue
                    d = source[i, role]["measured"]
                    m = data.get((i, role), {})
                    out.writerow(
                        [
                            model,
                            i,
                            "full" if i % 6 == 5 else "sliding",
                            role,
                            d * 1e6,
                            pairs[role][i],
                            200 * math.sqrt(d),
                            initial[role][i],
                            m.get("normal_deg"),
                            m.get("swapped_deg"),
                            m.get("n"),
                        ]
                    )
            measured = list(data.values())
            swa = [i for i in range(depth) if i % 6 != 5]
            full = range(5, depth, 6)
            by_role = {}
            for role in ROLES:
                good = [x for x in initial[role] if x is not None]
                first = [x for x in pairs[role][: depth // 3] if x is not None]
                last = [x for x in pairs[role][-depth // 3 :] if x is not None]
                by_role[role] = dict(
                    usable=len(good),
                    total=sum(x is not None for x in pairs[role]),
                    median_initial_deg=median(good) if good else None,
                    pair_first_third_deg=median(first),
                    pair_last_third_deg=median(last),
                )
            vo = [i for i in swa if initial["v"][i] is not None and initial["o"][i] is not None]
            contrast = dict(
                paired=len(vo),
                initial_v_lt_o=sum(initial["v"][i] < initial["o"][i] for i in vo),
                swapped_v_lt_o=sum(
                    data[i, "v"]["swapped_deg"] < data[i, "o"]["swapped_deg"] for i in vo
                ),
                pair_v_lt_o=sum(pairs["v"][i] < pairs["o"][i] for i in vo),
                median_o_minus_v_deg=median(initial["o"][i] - initial["v"][i] for i in vo),
            )
            metrics[model]["layer_angles"] = dict(
                same_layer_vo=contrast,
                by_role=by_role,
                n=len(measured),
                swa_k_gt_v=sum(pairs["k"][i] > pairs["v"][i] for i in swa),
                full_k_lowest=sum(pairs["k"][i] < min(pairs["k"][i - 5 : i]) for i in full),
                median_swapped_deg=median(m["swapped_deg"] for m in measured),
                positive_both=sum(min(m["even_dot"], m["odd_dot"]) > 0 for m in measured),
                closer_truncated=sum(m["deg"] < m["normal_deg"] for m in measured),
            )
    return charts


def summarize_tokens(root, metrics):
    values = json.loads((root / "token-inputs.json").read_text())
    edges = values["edges"] + [None]
    with (root / "frequency.csv").open("w", encoding="utf-8", newline="") as fp:
        out = csv.writer(fp)
        out.writerow(
            [
                "model",
                "cohort",
                "per_million_low",
                "per_million_high",
                "types",
                "median_angle_deg",
                "median_d_ppm",
                "two_min_deg",
                "two_max_deg",
                "four_min_deg",
                "four_max_deg",
            ]
        )
        for name, model in values["models"].items():
            for cohort in ("all", "space"):
                group = model[cohort]
                assert len(group) == len(edges) - 1
                for lo, hi, record in zip(edges, edges[1:], group):
                    out.writerow(
                        [
                            name,
                            cohort,
                            lo,
                            hi,
                            record["n"],
                            record["angle"],
                            record["d_ppm"],
                            *record.get("bounds2", [None, None]),
                            *record.get("bounds4", [None, None]),
                        ]
                    )
            low = model["all"][edges.index(300)]
            high = model["all"][edges.index(3000)]
            metrics[name]["frequency"] = dict(
                tokens=model["tokens"],
                types=model["seen"],
                central3=model["central3"],
                median_deg=model["median"],
                lt80=model["lt80"],
                control_lt80=model["ctrl_lt80"],
                below70=model["lt70"],
                common_below70=model["common_lt70"],
                rebound_deg=high["angle"] - low["angle"],
            )
    metrics["matched_pairs"] = values["pairs"]
