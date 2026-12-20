"""Verify replayed gains against compact fingerprints of released tensors."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .checkpoint import as_bfloat
from .scales import SPECS, Scales

RELEASES = json.loads((Path(__file__).with_name("data") / "releases.json").read_text())


def gain_digest(g):
    """Use HF tensor order within each layer and hash BF16 expanded to LE FP32.

    The observations were collected with NGemma's read/check loop, which
    hashes the actual values in the shard before any transformation.
    """
    h = hashlib.sha256()
    for i in range(g.n):
        dim = 512 if (i + 1) % g.period == 0 else 256
        arrays = [np.full(dim, g.q[i]), np.full(dim, g.k[i])]
        if g.stride == 7:
            arrays.extend([g.router[i], g.expert[i]])
        for array in arrays:
            h.update(as_bfloat(array).astype("<f4").tobytes())
    return h.hexdigest()


def verify_gains(seed=42):
    """One digest covers every gain vector in one model."""
    matches = {}
    for name in SPECS:
        g = Scales(name, seed)
        matches[name] = gain_digest(g) == RELEASES[name]["gain_sha256"]
    return matches


def source_comparison(model):
    """Compare independently measured local fingerprints with the archive."""
    ref = RELEASES[model.g.name]
    got = model.signature
    return dict(
        reference_revision=ref["revision"],
        config=got["config.json"] == ref["config_sha256"],
        headers={k: v for k, v in got.items() if k.endswith(".safetensors")} == ref["headers"],
        gains=got["observed_scales"] == ref["gain_sha256"],
    )
