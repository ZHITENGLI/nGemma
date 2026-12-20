"""Optional independent replay of scalar, router and per-expert uniforms on CPU.

The check ends before the calibrated map from uniform variables to scales.
Use the separate audit for checkpoint values. No parameter is read here.
"""
import hashlib
import json
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np

from ngemma.scales import slot_keys, uniforms


def compare():
    jax.config.update("jax_threefry_partitionable", True)
    n = 240
    start = jax.random.key(42, impl="threefry2x32")

    def step(carry, _):
        carry, child = jax.random.split(carry)
        return carry, child

    _, sub = jax.lax.scan(step, start, None, length=n)
    keys = slot_keys(n)
    np.testing.assert_array_equal(
        np.asarray(jax.random.key_data(sub)), np.asarray(keys, dtype="u4")
    )

    def group(rows, d):
        ref = np.asarray(
            jax.vmap(lambda k: jax.random.uniform(k, (d,), dtype=jnp.float32))(sub[rows])
        )
        found = np.stack([uniforms(k, d) for k in keys[rows]])
        np.testing.assert_array_equal(ref.view("u4"), found.view("u4"))
        return dict(
            draws=len(ref),
            length=d,
            values=ref.size,
            mismatches=0,
            fp32_le_sha256=hashlib.sha256(ref.astype("<f4").tobytes()).hexdigest(),
        )

    return dict(
        jax=jax.__version__,
        seed=42,
        partitionable=True,
        key_words=n * 2,
        scalar=group(slice(None), 1),
        router=group(slice(3, 210, 7), 2816),
        expert=group(slice(4, 210, 7), 128),
    )


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2))
