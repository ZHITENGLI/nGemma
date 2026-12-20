"""Read both sets of shards and check every byte against the storage recipe."""

import argparse
import json
import math
from pathlib import Path

from ngemma import NGemma
from ngemma.export import AUXILIARY, StorageView


def same_bytes(src, dst, count):
    if count < 0:
        raise ValueError("Overlapping tensor regions")
    while count:
        size = min(count, 2 ** 22)
        raw = src.read(size)
        if len(raw) != size or raw != dst.read(size):
            raise ValueError(f"Passthrough mismatch near byte {dst.tell()} in {dst.name}")
        count -= size


def verify(model, dest):
    dest = Path(dest)
    view = StorageView(model)
    manifest = json.loads((dest / "ngemma-export.json").read_text())
    if manifest["config_and_header_digests"] != model.signature or manifest[
        "affected_tensors"
    ] != len(view.changed):
        raise ValueError("Unexpected source fingerprint or changed-tensor count")
    for path in model.root.iterdir():
        if path.name in AUXILIARY and path.is_file():
            with path.open("rb") as src, (dest / path.name).open("rb") as dst:
                same_bytes(src, dst, path.stat().st_size)
                if dst.read(1):
                    raise ValueError(f"Extra bytes in {path.name}")
    shards = sorted(model.root.glob("*.safetensors"))
    if {p.name for p in shards} != {p.name for p in dest.glob("*.safetensors")}:
        raise ValueError("Unexpected shard list")
    changed = passed = total = 0
    for source in shards:
        output = dest / source.name
        size = source.stat().st_size
        if output.stat().st_size != size:
            raise ValueError(f"Length mismatch in {output.name}")
        order = sorted(
            (model.index[k][1], k) for k in view.changed if model.index[k][0] == source
        )
        with source.open("rb") as src, output.open("rb") as dst:
            for offset, key in order:
                passed += offset - src.tell()
                same_bytes(src, dst, offset - src.tell())
                desc = model.index[key][-1]
                n, *rest = desc["shape"]
                # Exercise different block boundaries from the exporter.
                step = max(1, (2 ** 19) // math.prod(rest))
                for i in range(0, n, step):
                    expected = view.read(key, slice(i, i + step))
                    if desc["dtype"] == "BF16":
                        expected = (expected.view("<u4") >> 16).astype("<u2")
                    if expected.tobytes() != dst.read(expected.nbytes):
                        raise ValueError(f"Value mismatch at {key} near row {i}")
                    src.seek(expected.nbytes, 1)
                    changed += expected.size
            passed += size - src.tell()
            same_bytes(src, dst, size - src.tell())
            total += size
    return dict(
        affected_tensors=len(view.changed),
        changed_values=changed,
        passthrough_bytes=passed,
        total_shard_bytes=total,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    print(json.dumps(verify(NGemma(args.source), args.destination), indent=2))
