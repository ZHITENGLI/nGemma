"""Regenerate the README figure from unrounded measured radii. Requires NumPy."""

from collections import defaultdict
from pathlib import Path
from xml.sax.saxutils import escape

from ngemma import SPECS, Scales
from ngemma.experiment import read_csv, summarize


def render():
    series = defaultdict(list)
    for name, i, k, r in read_csv():
        series[name].append((i, k, r))
    data = []
    for name in SPECS:
        g = Scales(name)
        stats, raw = summarize(series[name], g)
        data.append((name, stats, raw, {t: r / float(g.s[t]) for t, r in raw.items()}))

    parts = [
        '<svg viewBox="0 0 1100 486" width="1100" height="486" xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="title detail">',
        '<title id="title">Gemma 4 and nGemma projection radii</title>',
        '<desc id="detail">Before and after removal of the shared scale sequence. Radius deviation from one is enlarged 100 times on the right. Each tick is a group at its actual draw index.</desc>',
        """<style>
    text { font: 16px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #192e31; font-variant-numeric: tabular-nums }
    .sub { font-size:15px; fill:#52666a }
    .model { font-size:18px; font-weight:600 }
    .head { font-size:24px; font-weight:650 }
    .count { font-size:29px; font-weight:680 }
    .raw { fill:#a54820 }
    .clean { fill:#006e5c }
    .grid { stroke:#dce4df; stroke-dasharray:3 4 }
    .base { stroke:#9fafa9 }
  </style>""",
        '<rect width="1100" height="486" rx="19" fill="#f8faf7"/>',
    ]
    add = parts.append

    def label(x, y, value, cls="", anchor="start"):
        add(
            f'<text x="{x}" y="{y}" class="{cls}" text-anchor="{anchor}">{escape(str(value))}</text>'
        )

    label(30, 40, "Projection groups within 0.05% of unit radius", "head")
    label(1068, 39, "Gemma 4 Base   /   BF16", "sub", "end")
    add('<path d="M30 58H1070" stroke="#cddbd6"/>')
    label(30, 103, "Model", "model")
    label(30, 128, "Groups", "sub")
    for i, (name, stats, _, _) in enumerate(data):
        y = 174 + 58 * i
        label(30, y - 2, name, "model")
        label(30, y + 17, stats["groups"]["total"], "sub")

    for panel, (title, x, scale, css, stroke) in enumerate(
        [("Gemma 4", 158, 0.05, "raw", "#bb592b"), ("nGemma", 644, 0.0005, "clean", "#02856d")]
    ):
        width = 422
        total = sum(d[1]["groups"]["total"] for d in data)
        key = "after" if panel else "before"
        count = sum(d[1]["groups"][key] for d in data)
        label(x, 101, title, "head")
        label(x + width, 101, f"{count} / {total}", "count " + css, "end")
        label(
            x,
            127,
            "±0.05% around 1   ·   100× vertical zoom" if panel else "±5% around 1",
            "sub",
        )
        for t in (0, 60, 120, 180, 239):
            xt = round(x + width * t / 239, 2)
            add(f'<path d="M{xt} 145V433" class="grid"/>')
            label(xt, 451, t, "sub", "middle")
        label(x + width / 2, 474, "Draw index", "sub", "middle")
        for i, (_, _, before, after) in enumerate(data):
            y = 174 + 58 * i
            r = after if panel else before
            end = x + width * max(r) / 239
            add(f'<path d="M{x} {y}H{end:.2f}" class="base"/>')
            # Lollipops run from r=1 to the signed radius deviation.
            path = []
            for t, val in r.items():
                xt = x + width * t / 239
                dy = -(val - 1) / scale * 23
                if abs(dy) < 0.12:
                    dy = 0
                path.append(f"M{xt:.1f} {y}v{dy:.2f}")
            add(
                f'<path d="{"".join(path)}" stroke="{stroke}" stroke-width="1.5" stroke-linecap="round" fill="none"/>'
            )
    add("</svg>")
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "docs" / "radii.svg"
    path.write_text(render(), encoding="utf-8")
