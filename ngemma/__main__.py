"""Command line for reproducible analysis of Gemma 4 Base."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .checkpoint import NGemma
from .experiment import DATA, reproduce, table
from .export import export
from .gains import source_comparison
from .measure import measure
from .scales import SPECS, Scales


def parser():
    p = argparse.ArgumentParser(prog="ngemma", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    rep = sub.add_parser(
        "reproduce", help="Recompute radii and alignment from the included table or a new CSV"
    )
    rep.add_argument("--csv", type=Path, help="Read a local file produced by measure")
    rep.add_argument(
        "--seed", type=int, default=42, help="Change only the predicted scalars (default 42)"
    )
    rep.add_argument("--json", action="store_true", help="Include unrounded statistics")
    show = sub.add_parser(
        "explain", help="Print predicted positions and gains for a zero-based layer"
    )
    show.add_argument("variant", choices=SPECS)
    show.add_argument("layer", type=int)
    inspect = sub.add_parser(
        "inspect", help="Check a local Base model and list affected tensors"
    )
    inspect.add_argument("model", type=Path)
    inspect.add_argument("--out", type=Path, help="Write a full manifest to a new JSON file")
    for command, desc in (
        ("measure", "Measure uncorrected matrix radii and write a new CSV"),
        ("export", "Write new normalized safetensors shards at source precision"),
    ):
        cmd = sub.add_parser(command, help=desc)
        cmd.add_argument("model", type=Path)
        cmd.add_argument("destination", type=Path)
    return p


def run(args):
    if args.command == "reproduce":
        report = (
            reproduce(args.csv, args.seed, required=None)
            if args.csv is not None
            else reproduce(DATA, args.seed)
        )
        return report if args.json else table(report)
    if args.command == "explain":
        g = Scales(args.variant)
        if not 0 <= args.layer < g.n:
            raise ValueError(f"Expected a layer in [0, {g.n-1}]")
        return g.describe(args.layer)
    m = NGemma(args.model)
    if args.command == "inspect":
        view = m.manifest()
        if args.out:
            if m.root.resolve() in args.out.resolve().parents:
                raise ValueError("Keep the manifest outside the source directory")
            with args.out.open("x", encoding="utf-8") as stream:
                json.dump(view, stream, indent=2, allow_nan=False)
                stream.write("\n")
        return dict(
            variant=m.g.name,
            archived_fingerprints=source_comparison(m),
            layers=m.g.n,
            verified_qk_gains=2 * m.g.n,
            verified_router_channels=int(m.g.router.size) if m.g.stride == 7 else 0,
            verified_expert_scales=int(m.g.expert.size) if m.g.stride == 7 else 0,
            affected_tensors=sum(len(p.multipliers) for p in m.plans),
            rms_norm_eps=m.cfg["rms_norm_eps"],
            generation_config="unchanged",
        )
    if args.command == "measure":
        return measure(m, args.destination)
    return export(m, args.destination)


def main():
    p = parser()
    args = p.parse_args()
    try:
        result = run(args)
    except (ValueError, KeyError, OSError, EOFError) as exc:
        p.error(str(exc))
    print(result if isinstance(result, str) else json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
