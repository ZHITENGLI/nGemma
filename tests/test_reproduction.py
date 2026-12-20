"""Reproduce the published counts from observations, including counterexamples."""

import hashlib
import unittest

import numpy as np

from ngemma import SPECS, Scales
from ngemma.experiment import DATA, read_csv, reproduce, summarize
from ngemma.scales import bf, quantile, slot_keys, uniforms


class TestReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = reproduce()

    def test_article(self):
        r = self.report
        self.assertEqual(r["totals"]["groups"], dict(total=967, before=9, after=967))
        self.assertEqual(r["totals"]["matrices"], dict(total=9239, before=15, after=9239))
        self.assertEqual(r["totals"]["active"]["after"], 9163)
        self.assertEqual(r["closer"], 963)
        self.assertEqual(r["archived_gain_digests"], dict.fromkeys(SPECS, True))
        self.assertAlmostEqual(r["models"]["E4B"]["mean_abs_after_ppm"], 2.89, places=2)
        self.assertAlmostEqual(r["models"]["E2B"]["mean_abs_after_ppm"], 3.87, places=2)
        self.assertEqual(round(r["E4B_median_absolute_error_ppm"]["linear"]), 938)
        self.assertAlmostEqual(r["E4B_median_absolute_error_ppm"]["quantile"], 1.58, places=2)

    def test_alignment(self):
        for key, expected in [("pair", (3, 164, 164)), ("all_five", (0, 84, 84))]:
            a = self.report["alignment"][key]
            self.assertEqual(tuple(a[k] for k in ("by_name", "by_index", "total")), expected)
        self.assertAlmostEqual(
            self.report["alignment"]["pair"]["median_gap_by_name"], 0.03219, places=5
        )

    def test_seed_control(self):
        other = reproduce(seed=43)
        self.assertEqual(other["alignment"], self.report["alignment"])
        self.assertEqual(other["totals"]["groups"]["after"], 12)
        self.assertEqual(other["archived_gain_digests"], dict.fromkeys(SPECS, False))

    def test_independent_uniform_fingerprints(self):
        # Regenerate these little-endian FP32 digests with tools.check_jax.
        keys = slot_keys(240)
        for positions, d, expected in [
            (keys, 1, "532e5483f82764edcc5c87d54ea7903fb801ee25cde2fc0e23a7116dc2e7f15a"),
            (
                keys[3:210:7],
                2816,
                "0e7220a67a9655e2f7291dfa0a09724a0fc532893fa8320a39b3eae41d5b58ea",
            ),
            (
                keys[4:210:7],
                128,
                "9f04e191e667e21f7b991d5664fd296afcc2d9a921f8d1ccf94d4ea3fe5a846c",
            ),
        ]:
            a = np.stack([uniforms(k, d) for k in positions])
            self.assertEqual(hashlib.sha256(a.astype("<f4").tobytes()).hexdigest(), expected)

    def test_position_six(self):
        a, b = Scales("E4B"), Scales("31B")
        self.assertEqual(a.slots(1)["o"], 6)
        self.assertEqual(b.slots(1)["gate_up"], 6)
        self.assertEqual(a.s[6], b.s[6])
        self.assertEqual(round(quantile(a.u[6]), 6), 0.964549)
        np.testing.assert_array_equal(np.argsort(a.u[:6]), [2, 1, 0, 3, 5, 4])
        self.assertTrue(np.max(np.abs([s - quantile(u) for s, u in zip(b.s, b.u)])) < 3e-6)

    def test_schedules(self):
        for name in SPECS:
            g = Scales(name)
            for i in range(g.first_shared, g.n):
                self.assertLess(g.source[i], g.first_shared)
                self.assertEqual(g.k[i], g.k[g.source[i]])
                self.assertEqual(g.product[i], g.product[g.source[i]])
            self.assertTrue(np.max(np.abs(g.q * g.k - g.product)) < 1e-6)
        g = Scales("26B-A4B")
        np.testing.assert_array_equal(g.router_s[:, 0], g.s[3::7])
        self.assertEqual(g.expert_s.shape, (30, 128))

    def test_bf16_ties_to_even(self):
        words = np.array([0x3F808000, 0x3F818000, 0xBF818000], dtype="u4")
        np.testing.assert_array_equal(bf(words.view("f4")), [0x3F80, 0x3F82, 0xBF82])

    def test_incomplete_or_duplicate(self):
        rows = [(i, k, r) for n, i, k, r in read_csv() if n == "31B"]
        g = Scales("31B")
        for bad in (rows[:-1], rows + [rows[0]], rows[:-1] + [rows[0]]):
            with self.assertRaisesRegex(ValueError, "inventory"):
                summarize(bad, g)
        i, k, _ = rows[0]
        for v in (float("nan"), -1.0):
            with self.assertRaisesRegex(ValueError, "positive"):
                summarize([(i, k, v)] + rows[1:], g)

    def test_file_digest(self):
        self.assertEqual(
            hashlib.sha256(DATA.read_bytes()).hexdigest(),
            "179a56e792b44aced62f9efc517a23e3f68ed2781340d5bd2d0a72cd7104579a",
        )


if __name__ == "__main__":
    unittest.main()
