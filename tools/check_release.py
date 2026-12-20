"""Remeasure a local Base release and compare it with the bundled CSV."""

import argparse
import json
from pathlib import Path

from ngemma import NGemma
from ngemma.experiment import read_csv, summarize
from ngemma.gains import source_comparison
from ngemma.measure import measurements


def compare(model, tolerance=1e-6):
    name = model.g.name
    ref = sorted((i, k, r) for m, i, k, r in read_csv() if m == name)
    got = sorted(measurements(model))
    # Within an expert bank we compare sorted radii, with no expert IDs.
    if [(i, k) for i, k, _ in ref] != [(i, k) for i, k, _ in got]:
        raise ValueError(f"Different matrix layouts for {name}")
    gaps = [abs(x[-1] - y[-1]) for x, y in zip(ref, got)]
    stats, _ = summarize(got, model.g)
    return dict(
        model=name,
        fingerprints=source_comparison(model),
        total=len(got),
        outside_tolerance=sum(d > tolerance for d in gaps),
        tolerance=tolerance,
        max_abs_difference=max(gaps),
        groups=stats["groups"],
        matrices=stats["matrices"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", type=Path)
    args = p.parse_args()
    failed = False
    for path in args.models:
        result = compare(NGemma(path))
        print(json.dumps(result, sort_keys=True), flush=True)
        failed |= bool(result["outside_tolerance"])
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
