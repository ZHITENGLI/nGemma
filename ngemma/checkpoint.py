"""A lazy, read-only view of a local Gemma 4 Base safetensors release."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .scales import SPECS, Scales, bf

PREFIX = "model.language_model."


def _unique(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("Duplicate key in safetensors header")
    return obj


def _validate_spans(header, payload):
    """Fail closed on aliasing or holes, including in passthrough tensors."""
    intervals = []
    for name, desc in header.items():
        if name == "__metadata__":
            continue
        a, b = desc["data_offsets"]
        if type(a) is not int or type(b) is not int or not 0 <= a <= b <= payload:
            raise ValueError("Invalid data offsets for " + name)
        intervals.append((a, b))
    pos = 0
    for a, b in sorted(intervals):
        if a != pos:
            raise ValueError("Overlapping or missing data in safetensors shard")
        pos = b
    if pos != payload:
        raise ValueError("Unaccounted data in safetensors shard")


def as_bfloat(x):
    return (bf(x).astype("<u4") << np.uint32(16)).view("<f4")


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def matched(values, expected, name):
    """Accept exact calibrated float32 or its nearest-even BF16 image."""
    got = np.asarray(values, dtype="f4")
    want = np.broadcast_to(np.asarray(expected, dtype="f4"), got.shape)
    if not (np.array_equal(got, want) or np.array_equal(got, as_bfloat(want))):
        raise ValueError("Unexpected scale for " + name + "; verify Base revision and mapping")
    return got


class Plan:
    """Map released tensor names to scale factors for one text block."""

    def __init__(self, g, i, q, k, eps, router=None, expert=None):
        self.index = i
        self.info = g.describe(i)
        ss = self.info["multipliers"]
        self.multipliers = {}

        q = float(q)
        k = float(k)
        if min(q, k, eps) <= 0 or not math.isfinite(q + k + eps):
            raise ValueError("Nonpositive or nonfinite gain/epsilon")
        c = float(g.product[i])
        self.multipliers["self_attn.q_norm.weight"] = 1 / q
        self.multipliers["self_attn.k_norm.weight"] = c / k

        def pair(pre, projections, s):
            self.multipliers[pre + ".weight"] = s
            for key in projections:
                self.multipliers[key] = 1 / s

        def write(projection, s):
            self.multipliers[projection + ".weight"] = 1 / s

        pair("input_layernorm", [f"self_attn.{x}_proj.weight" for x in "qkv"], ss["qkv"])
        pair(
            "pre_feedforward_layernorm",
            ["mlp.gate_proj.weight", "mlp.up_proj.weight"],
            ss["gate_up"],
        )
        write("self_attn.o_proj", ss["o"])
        write("mlp.down_proj", ss["down"])
        if g.stride == 5:
            write("per_layer_projection", ss["ple"])
        if g.stride == 7:
            # The router + expert factors are stored BF16 in the public model.
            # Absorb measured rounded scales so the effective logits/mixture stay fixed.
            r = np.asarray(router, dtype="f8")
            e = np.asarray(expert, dtype="f8")
            if (
                r.shape != (g.width,)
                or e.shape != (128,)
                or not (np.all(r > 0) and np.all(e > 0))
            ):
                raise ValueError("Bad 26B router scales")
            pair("pre_feedforward_layernorm_2", ["experts.gate_up_proj"], ss["expert_gate_up"])
            self.multipliers.update(
                {
                    "router.scale": 32 / r,
                    "router.proj.weight": (r / 32)[None, :],
                    "router.per_expert_scale": 1 / e,
                    "experts.down_proj": e[:, None, None],
                }
            )
        self.info.update(observed_q=q, observed_source_k=k)

    def factor(self, key, rows=None):
        factor = self.multipliers.get(key, 1.0)
        if rows is not None and isinstance(factor, np.ndarray):
            if factor.shape[0] != 1:
                factor = factor[rows]
            elif isinstance(rows, (int, np.integer)):
                factor = factor[0]
        return factor

    def apply(self, key, x, rows=None, dtype="f4"):
        if np.dtype(dtype) not in (np.dtype("f4"), np.dtype("f8")):
            raise ValueError("Use float32 for BF16 sources, float64 for FP32 audits")
        f = np.asarray(self.factor(key, rows), dtype=dtype)
        a = np.asarray(x, dtype=dtype)
        result = a * f
        # Force exact constants even if a reciprocal rounded at working precision.
        target = {
            "self_attn.q_norm.weight": 1.0,
            "self_attn.k_norm.weight": self.info["qk_product"],
            "router.scale": 32.0,
            "router.per_expert_scale": 1.0,
        }.get(key)
        if target is not None:
            result = np.full_like(result, target)
        if result.shape != a.shape:
            raise ValueError("Unexpected broadcast for " + key)
        return result

    def manifest(self):
        def value(x):
            if np.ndim(x) == 0:
                return float(x)
            return {"shape": list(x.shape), "f64_sha256": digest(x.astype("<f8"))}

        return dict(
            self.info, weight_factors={k: value(v) for k, v in self.multipliers.items()}
        )


class NGemma:
    """Lazy normalized CPU view. Rows may be slices, or arrays of indices."""

    def __init__(self, root):
        self.root = Path(root)
        config = (self.root / "config.json").read_bytes()
        outer = json.loads(config)
        c = self.cfg = outer.get("text_config", outer)
        choices = [
            m for m, sp in SPECS.items() if sp[:2] == (c["num_hidden_layers"], c["hidden_size"])
        ]
        if len(choices) != 1 or c.get("attention_bias", False):
            raise ValueError("Unsupported Gemma text topology or attention bias")
        # The 12B release labels this same projection layout as Unified.
        types = {"gemma4_text"}
        if choices[0] == "12B":
            types.add("gemma4_unified_text")
        if c.get("model_type", "gemma4_text") not in types:
            raise ValueError("Unexpected Gemma 4 text configuration")
        self.g = g = Scales(choices[0])
        if (
            c["layer_types"]
            != [
                "full_attention" if (i + 1) % g.period == 0 else "sliding_attention"
                for i in range(g.n)
            ]
            or g.n - int(c.get("num_kv_shared_layers") or 0) != g.first_shared
            or int(c.get("hidden_size_per_layer_input") or 0) != (256 if g.stride == 5 else 0)
            or int(c.get("num_experts") or 0) != (128 if g.stride == 7 else 0)
        ):
            raise ValueError("Layer layout mismatch")
        if c.get("attention_k_eq_v", False) != (g.stride != 5):
            raise ValueError("Unexpected full-attention K/V layout")
        self.signature = {"config.json": hashlib.sha256(config).hexdigest()}
        self.index = {}
        for path in sorted(self.root.glob("*.safetensors")):
            size = path.stat().st_size
            with path.open("rb") as stream:
                n = int.from_bytes(stream.read(8), "little")
                if not 0 < n < min(100_000_000, size - 8):
                    raise ValueError("Invalid header length")
                raw = stream.read(n)
            self.signature[path.name] = hashlib.sha256(raw).hexdigest()
            header = json.loads(raw, object_pairs_hook=_unique)
            _validate_spans(header, size - 8 - n)
            for key, d in header.items():
                if not key.startswith(PREFIX):
                    continue
                short = key[len(PREFIX) :]
                start, end = d["data_offsets"]
                item = {"BF16": 2, "F32": 4}.get(d["dtype"])
                if (
                    short in self.index
                    or item is None
                    or not 0 <= start < end <= size - 8 - n
                    or not d["shape"]
                    or not all(type(x) is int and x > 0 for x in d["shape"])
                    or math.prod(d["shape"]) * item != end - start
                ):
                    raise ValueError("Bad header, duplicate, or unsupported dtype for " + key)
                self.index[short] = path, 8 + n + start, d
        if not self.index:
            raise ValueError(f"No {PREFIX} tensors in the supplied directory")
        self.plans = []
        bound = hashlib.sha256()
        for i in range(g.n):
            prefix = f"layers.{i}."

            def check(key, expected):
                if prefix + key not in self.index:
                    raise ValueError("Missing gain " + prefix + key)
                a = self.read(prefix + key)
                if (
                    not a.size
                    or a.ndim != 1
                    or (np.ndim(expected) and a.shape != expected.shape)
                ):
                    raise ValueError("Bad scale vector shape")
                got = matched(a, expected, prefix + key)
                bound.update(got.astype("<f4").tobytes())
                return got

            q = check("self_attn.q_norm.weight", g.q[i])[0]
            k = check("self_attn.k_norm.weight", g.k[i])[0]
            self_k = k
            if i >= g.first_shared:
                k = self.plans[int(g.source[i])].info["observed_source_k"]
                if self_k != k:
                    raise ValueError("Shared K source mismatch")
            router = check("router.scale", g.router[i]) if g.stride == 7 else None
            expert = check("router.per_expert_scale", g.expert[i]) if g.stride == 7 else None
            plan = Plan(g, i, q, k, c["rms_norm_eps"], router, expert)
            for key in list(plan.multipliers):
                if prefix + key not in self.index:
                    if (
                        key == "self_attn.v_proj.weight"
                        and c.get("attention_k_eq_v")
                        and c["layer_types"][i] == "full_attention"
                    ):
                        del plan.multipliers[key]
                    else:
                        raise ValueError("Missing required tensor " + prefix + key)
            full = c["layer_types"][i] == "full_attention"
            if (
                full
                and c.get("attention_k_eq_v")
                and prefix + "self_attn.v_proj.weight" in self.index
            ):
                raise ValueError("Expected K=V in global attention")
            dim = c.get("global_head_dim" if full else "head_dim")
            if dim:
                for local in ("self_attn.q_norm.weight", "self_attn.k_norm.weight"):
                    if self.index[prefix + local][-1]["shape"] != [dim]:
                        raise ValueError("Unexpected head dimension for " + prefix + local)
            self.plans.append(plan)
        self.signature["observed_scales"] = bound.hexdigest()

    def read(self, key, rows=None):
        """Read a released tensor or select rows on its first axis."""
        path, offset, d = self.index[key]
        a = np.memmap(
            path,
            dtype=("<u2" if d["dtype"] == "BF16" else "<f4"),
            mode="r",
            offset=offset,
            shape=tuple(d["shape"]),
        )
        if rows is not None:
            a = a[rows]
        if a.size > 128_000_000:
            raise ValueError("Request a slice, at most 128M elements")
        if d["dtype"] == "BF16":
            return (a.astype("<u4") << np.uint32(16)).view("<f4")
        return np.array(a, dtype="f4", copy=True)

    def tensor(self, key, rows=None, dtype="f4"):
        """Read in nGemma coordinates, computing factors at the requested precision."""
        x = self.read(key, rows)
        if key.startswith("layers."):
            _, layer, local = key.split(".", 2)
            return self.plans[int(layer)].apply(local, x, rows=rows, dtype=dtype)
        return x.astype(dtype, copy=False)

    def manifest(self):
        """Small JSON recipe. Vector factors are identified by shape and hash."""
        products = dict(zip(self.cfg["layer_types"], map(float, self.g.product)))
        return dict(
            schema="ngemma-view/1",
            variant=self.g.name,
            header_and_gain_digests=self.signature,
            seed=42,
            shape_changes=False,
            generation_config="unchanged",
            rms_norm_eps=self.cfg["rms_norm_eps"],
            nominal_qk_gain=products,
            attention_multiplier=1.0,
            layers=[p.manifest() for p in self.plans],
        )
