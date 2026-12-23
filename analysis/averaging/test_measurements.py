"""Local tests for the optional raw-data readers, using short synthetic arrays only."""
import math
import unittest

import numpy as np

import backbone
import replay
import rescan
import tokens
import vocabulary


class ProjectionTests(unittest.TestCase):
    def test_scope_counter(self):
        rescan.test_stream()
        self.assertEqual(replay.embedding_key(42), (112088366, 1326519432))
        key = backbone.matrix_key("attn.k_einsum", 17)
        self.assertEqual(key, (577838284, 4139749052))
        self.assertEqual(backbone.matrix_key("attn.kv_einsum", 18), (1557261350, 4093391683))
        self.assertNotEqual(key, backbone.matrix_key("attn.k_einsum", 23))
        ids = rescan.random_bins(42, 0, 4, key=key)
        np.testing.assert_array_equal(ids, [57392, 1580013, 4192221, 2455546])
        x = rescan.random_bins(42, 2 ** 27, 192, key=key)
        y = [replay.threefry(key, 0, i) for i in range(2 ** 27, 2 ** 27 + 192)]
        np.testing.assert_array_equal(x, [(a ^ b) >> 9 for a, b in y])

    def test_pair_geometry(self):
        # Two unit vectors at 60 and 80 degrees from the same starting direction.
        v = np.array(replay.initial("E2B", 1813))
        self.assertAlmostEqual(float(v @ v), 1.0)
        v = np.array(replay.initial("31B", 1813))
        e = np.zeros_like(v)
        e[:2] = -v[1], v[0]
        e /= np.linalg.norm(e)

        def at(deg):
            return math.cos(math.radians(deg)) * v + math.sin(math.radians(deg)) * e

        result = replay.measure("31B", 1813, (at(60) + at(80)) / 2)
        self.assertAlmostEqual(result["net_deg"], 70.0)
        self.assertAlmostEqual(result["pair_deg"], 20.0)
        np.testing.assert_allclose(result["bounds_two"], [60.0, 80.0])
        self.assertNotIn("pair_deg", replay.measure("E2B", 1813, replay.initial("E2B", 1813)))
        with self.assertRaises(ValueError):
            replay.measure("31B", 1813, [0.0] * 5376)

    def test_midpoints(self):
        # Count all 16 combinations of the last two bits of each input.
        x = np.arange(0x3FA00000, 0x3FA00004, dtype="u4").view("f4")
        mid = (x[None, :] + x[:, None]) * np.float32(0.5)
        self.assertEqual(int(((mid.view("u4") & 1) == 0).sum()), 12)

    def test_boundary_and_parity(self):
        # Magnitudes below 1, the first eight ticks and the upper cut are excluded.
        raw = np.array(
            [
                0x3F7FFFFF,
                0x3F800000,
                0x3F800007,
                0x3F800008,
                0xBF800009,
                0x3F80000A,
                0x3F880000,
            ],
            dtype="u4",
        ).view("f4")
        p = backbone.right_profile(raw, 1.0, 4)
        self.assertEqual(p.shape, (40, 2))
        np.testing.assert_array_equal(p[0], [2, 1])
        self.assertEqual(int(p.sum()), 3)
        # One product can have two preimages. Neither parity from its pair may enter.
        x = np.arange(0x3F900400, 0x3F900C00, dtype="u4").view("f4")
        scale = np.float32(0.968)
        y = x * scale
        keep = backbone.unique(y, x, scale)
        np.testing.assert_array_equal(keep[::2], keep[1::2])
        self.assertTrue(keep.any() and not keep.all())
        self.assertTrue(((y[keep] / scale) == x[keep]).all())

    def test_fused_layout_and_swap(self):
        self.assertIn(("attn.k_einsum", ("k",)), list(backbone.scopes("26B-A4B", 17)))
        self.assertIn(("attn.kv_einsum", ("k", "v")), list(backbone.scopes("26B-A4B", 18)))
        self.assertIn(("mlp.gating_einsum", ("gate", "up")), list(backbone.scopes("31B", 17)))

        class ToyTable:
            def __getitem__(self, ids):
                return (ids.astype("f8") - 4194304) / 4194304

        table = ToyTable()
        k = backbone.matrix_key("attn.kv_einsum", 18)
        a = table[rescan.random_bins(42, 512, 512, key=k)].astype("f4")
        p = backbone.products(a, k, 512, (table, table))
        m = backbone.angles(backbone.dot(a, a), p)
        self.assertLess(m["deg"], 1.0e-4)
        self.assertGreater(m["swapped_deg"], 70)
        f = backbone.products(a[:128], k, 512, (table, table))
        g = backbone.products(a[128:], k, 640, (table, table))
        np.testing.assert_allclose(f + g, p)


class WordTests(unittest.TestCase):
    def test_counts(self):
        a = np.array([[0.75, 0.875, -0.75, -0.625]], "f4")
        n, evens = vocabulary.center_counts(a)
        self.assertEqual((int(n[0]), int(evens[0])), (3, 3))
        freq, docs, n = tokens.occurrences([[0, 0, 1], [1, 1], [], [3]], 4)
        np.testing.assert_array_equal(freq, [2, 3, 0, 1])
        np.testing.assert_array_equal(docs, [1, 2, 0, 1])
        self.assertEqual(n, 4)
        offset, runs = tokens.histogram(np.array([84.99, 85.002, 84.997, 85.02]))
        self.assertEqual((offset, runs), (8499, [1, 2, 0, 1]))

    def test_pairing(self):
        names = {i: t for i, t in enumerate(["▁dog", "▁cat", "▁bat", "▁baton", "Dog", "▁bat1"])}
        tf = np.array([1000, 1080, 1111, 1001, 1001, 1003])
        df = np.array([500, 900, 870, 200, 100, 50])
        left, right = tokens.pair_ids(names, tf, df, 1000, True)
        self.assertEqual((left.tolist(), right.tolist()), ([1], [0]))
        self.assertGreater(df[left[0]], df[right[0]])


if __name__ == "__main__":
    unittest.main()
