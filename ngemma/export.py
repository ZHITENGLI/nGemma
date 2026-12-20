"""Stream normalized tensors into new shards at the source storage precision."""
import json
import math
import shutil
import tempfile
from pathlib import Path

import numpy as np

from .checkpoint import NGemma, as_bfloat

AUXILIARY = {
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "processor_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "image_processor_config.json",
    "audio_processor_config.json",
    "chat_template.jinja",
    "chat_template.json",
    "model.safetensors.index.json",
    "LICENSE",
    "LICENSE.txt",
    "NOTICE",
    "NOTICE.txt",
    "LICENSE.md",
    "NOTICE.md",
    "USE_POLICY.md",
}


class StorageView:
    """Read exactly the arrays that the optional exporter would write."""

    def __init__(self, m):
        self.model = m
        self.cfg = m.cfg
        self.g = m.g
        self.plans = m.plans
        self.changed = {
            f"layers.{i}.{key}" for i, p in enumerate(m.plans) for key in p.multipliers
        }

    def read(self, key, rows=None):
        if key not in self.changed:
            return self.model.read(key, rows)
        out = self.model.tensor(key, rows, dtype="f8").astype("<f4")
        if self.model.index[key][-1]["dtype"] == "BF16":
            out = as_bfloat(out)
        if not np.isfinite(out).all():
            raise ValueError("Nonfinite export at " + key)
        return out


def copy_span(src, dst, n):
    if n < 0:
        raise ValueError("Overlapping file regions")
    while n:
        b = src.read(min(n, 2 ** 22))
        if not b:
            raise EOFError("Input truncated")
        dst.write(b)
        n -= len(b)


def rewrite(view, source, target, work_elements=2 ** 20):
    index = view.model.index
    order = sorted((index[key][1], key) for key in view.changed if index[key][0] == source)
    with source.open("rb") as src, target.open("xb") as dst:
        for offset, key in order:
            copy_span(src, dst, offset - src.tell())
            desc = index[key][2]
            n, *rest = desc["shape"]
            size = desc["data_offsets"][1] - desc["data_offsets"][0]
            chunk = max(1, work_elements // math.prod(rest))
            for lo in range(0, n, chunk):
                vals = view.read(key, slice(lo, min(n, lo + chunk)))
                if desc["dtype"] == "BF16":
                    vals = (vals.view("<u4") >> 16).astype("<u2")
                dst.write(vals.tobytes())
            if dst.tell() != offset + size:
                raise ValueError("Output size changed at " + key)
            src.seek(offset + size)
        copy_span(src, dst, source.stat().st_size - src.tell())
    if target.stat().st_size != source.stat().st_size:
        raise ValueError("Length mismatch")
    return len(order)


def export(m: NGemma, dest):
    """Preserve the original layout. The destination must be a new directory."""
    dest = Path(dest).absolute()
    root = m.root.resolve()
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    if root in dest.resolve().parents:
        raise ValueError("Keep the new model outside the source directory")
    if not dest.parent.is_dir():
        raise ValueError("Destination parent must exist")
    view = StorageView(m)
    shards = sorted(m.root.glob("*.safetensors"))
    aux = sorted(f for f in m.root.iterdir() if f.name in AUXILIARY and f.is_file())
    if not shards or "config.json" not in [f.name for f in aux]:
        raise ValueError("Missing checkpoint or configuration")
    needed = sum(f.stat().st_size for f in shards + aux)
    if shutil.disk_usage(dest.parent).free < needed + 2 ** 27:
        raise OSError(f"Insufficient free space. The copy needs {needed} bytes plus overhead")
    # Reserve the destination exclusively. Only a successful build is marked
    # complete. A failed build never modifies input files or existing exports.
    dest.mkdir(mode=0o700, exist_ok=False)
    total = 0
    with tempfile.TemporaryDirectory(dir=dest) as td:
        stage = Path(td)
        for f in shards:
            total += rewrite(view, f, stage / f.name)
        if total != len(view.changed):
            raise ValueError("Changed tensor missing from source")
        for f in aux:
            shutil.copyfile(f, stage / f.name)
        meta = {
            "type": "nGemma normalized derivative",
            "variant": m.g.name,
            "affected_tensors": total,
            "shard_lengths_unchanged": True,
            "storage_dtype": "as in input",
            "shape_changes": False,
            "note": "Re-rounded values can change logits. Retain source terms and attribution.",
            "config_and_header_digests": m.signature,
        }
        (stage / "ngemma-export.json").write_text(json.dumps(meta, indent=2) + "\n")
        for f in sorted(stage.iterdir(), key=lambda f: f.name == "ngemma-export.json"):
            f.rename(dest / f.name)
    return meta
