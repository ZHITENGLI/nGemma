"""Exercise all five plans on reduced, sharded fixtures, without real weights."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ngemma.checkpoint import PREFIX, NGemma, Plan, as_bfloat
from ngemma.experiment import reproduce
from ngemma.export import StorageView, export, rewrite
from ngemma.measure import measure, projection_radius
from ngemma.scales import SPECS, Scales
from tools.check_export import verify


def make_fixture(root, name):
    g = Scales(name)
    config = {
        "text_config": dict(
            model_type="gemma4_unified_text" if name == "12B" else "gemma4_text",
            num_hidden_layers=g.n,
            hidden_size=g.width,
            layer_types=[
                "full_attention" if (i + 1) % g.period == 0 else "sliding_attention"
                for i in range(g.n)
            ],
            num_kv_shared_layers=g.n - g.first_shared,
            hidden_size_per_layer_input=256 if g.stride == 5 else 0,
            num_experts=128 if g.stride == 7 else 0,
            attention_k_eq_v=g.stride != 5,
            rms_norm_eps=1e-6,
        )
    }
    (root / "config.json").write_text(json.dumps(config))
    (root / "generation_config.json").write_text('{"temperature":1.0}')
    (root / "unrelated.md").write_text("Must stay out of output")
    rng = np.random.default_rng(21234)
    shards = [{}, {}]
    for i in range(g.n):
        router = g.router[i] if g.stride == 7 else None
        expert = g.expert[i] if g.stride == 7 else None
        p = Plan(g, i, g.q[i], g.k[i], 1e-6, router, expert)
        for k in p.multipliers:
            if k == "self_attn.v_proj.weight" and g.stride != 5 and (i + 1) % g.period == 0:
                continue
            shape = (5, 3) if "_proj.weight" in k or k.endswith("projection.weight") else (5,)
            if k == "router.proj.weight":
                shape = (2, g.width)
            if k.startswith("experts."):
                shape = (128, 2, 3)
            x = {
                "router.scale": router,
                "router.per_expert_scale": expert,
                "self_attn.q_norm.weight": np.full(4, g.q[i]),
                "self_attn.k_norm.weight": np.full(4, g.k[i]),
            }.get(k)
            if x is None:
                x = rng.normal(size=shape).astype("f4")
            shards[i % 2][PREFIX + f"layers.{i}." + k] = x
    shards[0][PREFIX + "embed_tokens.weight"] = rng.normal(size=(20, 4)).astype("f4")
    shards[1]["model.vision_tower.test"] = rng.normal(size=(5, 3)).astype("f4")
    for i, shard in enumerate(shards):
        header = {}
        data = bytearray()
        for j, (key, val) in enumerate(shard.items()):
            dtype = (
                "F32"
                if j % 7 == 0 and not key.endswith((".k_norm.weight", ".q_norm.weight"))
                else "BF16"
            )
            buf = (
                val.astype("<f4").tobytes()
                if dtype == "F32"
                else (as_bfloat(val).view("<u4") >> 16).astype("<u2").tobytes()
            )
            header[key] = dict(
                dtype=dtype,
                shape=list(val.shape),
                data_offsets=[len(data), len(data) + len(buf)],
            )
            data.extend(buf)
        raw = json.dumps(header).encode()
        raw += b" " * (-len(raw) % 8)
        (root / f"model-{i}.safetensors").write_bytes(
            len(raw).to_bytes(8, "little") + raw + data
        )


def digests(p):
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in p.iterdir()}


class TestExport(unittest.TestCase):
    def check(self, name):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "source"
            dest = Path(d) / "output"
            root.mkdir()
            make_fixture(root, name)
            original = digests(root)
            m = NGemma(root)
            config = m.manifest()
            self.assertEqual(config["generation_config"], "unchanged")
            self.assertEqual(config["rms_norm_eps"], m.cfg["rms_norm_eps"])
            self.assertEqual(config["attention_multiplier"], 1.0)
            with self.assertRaises(ValueError):
                export(m, root / "nested")
            with self.assertRaises(ValueError):
                measure(m, root / "results.csv")
            if name == "26B-A4B":
                for key in ("layers.0.router.proj.weight", "layers.0.experts.down_proj"):
                    np.testing.assert_array_equal(m.tensor(key, 1), m.tensor(key)[1])
            measured = Path(d) / "measurements.csv"
            check = measure(m, measured)
            self.assertEqual(check, reproduce(measured, required=(name,))["models"][name])
            with self.assertRaises(FileExistsError):
                measure(m, measured)
            self.assertEqual(
                check["matrices"]["total"], dict(zip(SPECS, [280, 336, 328, 7885, 410]))[name]
            )
            key = "layers.0.self_attn.q_proj.weight"
            original_r = np.linalg.norm(m.read(key).astype("f8")) / np.sqrt(5)
            self.assertAlmostEqual(projection_radius(m, key, work_elements=3), original_r)
            example = "layers.1.self_attn.o_proj.weight"
            np.testing.assert_allclose(
                m.tensor(example, dtype="f8"),
                m.read(example).astype("f8") / float(m.g.s[m.g.stride + 1]),
                rtol=2e-15,
            )
            view = StorageView(m)
            info = export(m, dest)
            verified = verify(m, dest)
            self.assertEqual(verified["affected_tensors"], len(view.changed))
            self.assertGreater(verified["changed_values"], 0)
            self.assertGreater(verified["passthrough_bytes"], 0)
            self.assertEqual(digests(root), original)
            self.assertEqual(info["affected_tensors"], len(view.changed))
            self.assertFalse((dest / "unrelated.md").exists())
            with self.assertRaises(FileExistsError):
                export(m, dest)
            for key in ["config.json", "generation_config.json"]:
                self.assertEqual((root / key).read_bytes(), (dest / key).read_bytes())
            for f in root.glob("*.safetensors"):
                rerun = Path(d) / f.name
                rewrite(view, f, rerun, work_elements=128)
                self.assertEqual((dest / f.name).read_bytes(), rerun.read_bytes())

                def tensors(path):
                    b = path.read_bytes()
                    n = int.from_bytes(b[:8], "little")
                    headers = json.loads(b[8 : 8 + n])

                    def decode(desc):
                        l, r = desc["data_offsets"]
                        raw = b[8 + n + l : 8 + n + r]
                        if desc["dtype"] == "F32":
                            a = np.frombuffer(raw, dtype="<f4")
                        else:
                            a = (np.frombuffer(raw, dtype="<u2").astype("<u4") << 16).view(
                                "<f4"
                            )
                        return a.reshape(desc["shape"])

                    return headers, {k: decode(v) for k, v in headers.items()}

                old, x = tensors(f)
                new, y = tensors(dest / f.name)
                self.assertEqual(old, new)
                for key, val in y.items():
                    k = key.removeprefix(PREFIX)
                    if k in view.changed:
                        np.testing.assert_array_equal(val, view.read(k))
                        if k.endswith("q_norm.weight"):
                            self.assertTrue((val == 1).all())
                        if k.endswith("k_norm.weight"):
                            self.assertTrue((val == m.g.product[int(k.split(".")[1])]).all())
                    else:
                        np.testing.assert_array_equal(val, x[key])

    def test_corrupt_copy(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "original"
            root.mkdir()
            make_fixture(root, "E2B")
            model = NGemma(root)
            dest = Path(d) / "normalized"
            export(model, dest)
            path, offset, _ = model.index["layers.0.self_attn.q_norm.weight"]
            with (dest / path.name).open("r+b") as stream:
                stream.seek(offset)
                stream.write(b"\x00\x00")
            with self.assertRaisesRegex(ValueError, "Value mismatch"):
                verify(model, dest)

    def test_wrong_architecture(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            make_fixture(root, "E2B")
            file = root / "config.json"
            data = json.loads(file.read_text())
            data["text_config"]["model_type"] = "gemma4_unified_text"
            file.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "configuration"):
                NGemma(root)

    def test_wrong_gain(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            make_fixture(root, "E2B")
            key = "layers.0.self_attn.q_norm.weight"
            path, offset, desc = NGemma(root).index[key]
            with path.open("r+b") as f:
                f.seek(offset)
                f.write(b"\\x00\\x00")
            with self.assertRaisesRegex(ValueError, "Unexpected scale"):
                NGemma(root)

    def test_index_overlap(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            make_fixture(root, "12B")
            path = root / "model-0.safetensors"
            raw = path.read_bytes()
            n = int.from_bytes(raw[:8], "little")
            header = json.loads(raw[8 : 8 + n])
            desc = list(header.values())
            desc[1]["data_offsets"] = desc[0]["data_offsets"]
            h = json.dumps(header).encode()
            path.write_bytes(len(h).to_bytes(8, "little") + h + raw[8 + n :])
            with self.assertRaisesRegex(ValueError, "Overlapping"):
                NGemma(root)

    def test_full_family(self):
        for name in ["E2B", "E4B", "12B", "26B-A4B", "31B"]:
            with self.subTest(name=name):
                self.check(name)


if __name__ == "__main__":
    unittest.main()
