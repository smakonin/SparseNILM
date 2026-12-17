"""Local checks for the ideal Grover search, budget policy and original-model bridge."""
import math
import unittest

import numpy as np

from demo import unpack
from experiment import INPUT, random_hit, read_case, validate_pair
from qsv import AnalyticOracle, SparseModel, VectorOracle, marked_probability, padded_size, search, statevector


class SearchTests(unittest.TestCase):
    def test_single_marked_of_four(self):
        psi = statevector([False, True, False, False], 1)
        np.testing.assert_allclose(psi, [0, 1, 0, 0], atol=1e-14)

    def test_zero_and_all_marked(self):
        for flag in (False, True):
            for steps in (0, 1, 3, 11):
                psi = statevector([flag]*8, steps)
                np.testing.assert_allclose(psi**2, np.full(8, .125), atol=1e-14)

    def test_amplitudes_exhaustive_small(self):
        for width in (1, 2, 4, 8, 16, 32):
            for k in range(width+1):
                mask = np.arange(width) < k
                for j in range(1 + math.ceil(math.sqrt(width))):
                    p = statevector(mask, j)**2
                    self.assertAlmostEqual(float(p.sum()), 1.)
                    self.assertAlmostEqual(float(p[mask].sum()), float(marked_probability(k, width, j)))

    def test_tie_and_padding(self):
        backend = AnalyticOracle([[.8, .8, .2, 0, .4]])
        np.testing.assert_array_equal(backend.counts[0], [0, 1, 3, 4, 2, 4, 4, 4])
        rows = np.zeros(8, dtype=int)
        for incumbent in range(8):
            old = np.full(8, incumbent)
            marked = np.flatnonzero(backend.better(rows, np.arange(8), old))
            np.testing.assert_array_equal(np.sort(backend.order[0,:len(marked)]), marked)
        out, = search(backend, 100, [200], np.random.default_rng(16))
        self.assertTrue((out.address == 0).all())

    def test_batched_sampling_vs_born_probabilities(self):
        # The same two-step amplification of two marked values among eight.
        for cls in (VectorOracle, AnalyticOracle):
            oracle = cls([[1., 4., 0., 3., 0., 0., 0.5, 0.]])
            r = np.zeros(8192, dtype=int)
            j = np.full(len(r), 2)
            got = oracle.sample(r, r, j, np.random.default_rng(43))
            expected = statevector([False, True, False, True, False, False, False, False], 2)**2
            np.testing.assert_allclose(np.bincount(got, minlength=8)/len(r), expected, atol=.02)

    def test_changing_threshold_sampling(self):
        # Independent scalar backend and fast trajectories at a partial budget.
        w = [[.35, .45, .15, .12, .87, .91, .25, 0]]
        rates = []
        for seed, cls in enumerate((VectorOracle, AnalyticOracle)):
            out, = search(cls(w), 4096, [6], np.random.default_rng(seed))
            rates.append(np.bincount(out.address[0], minlength=8)/4096)
        np.testing.assert_allclose(*rates, atol=.04)

    def test_no_early_success_signal(self):
        class Stub:
            width, size = 8, 1
            def sample(self, row, old, steps, rng):
                return np.zeros(len(row), dtype=np.int32)
            def better(self, row, candidate, old):
                return candidate < old
        trace = []
        snapshots = search(Stub(), 1, [1, 2, 19, 25], np.random.default_rng(163), trace)
        self.assertTrue(all(v.queries[0,0] <= v.budget for v in snapshots))
        self.assertTrue(all(len([t for t in trace if t[0] <= s.budget]) == s.checks[0,0] for s in snapshots))
        self.assertEqual(trace[1][-1], 0)
        self.assertGreater(len(trace), 3)

    def test_empty_singleton_and_budget(self):
        self.assertEqual([padded_size(n) for n in (0, 1, 3, 4, 7, 513)], [1, 1, 4, 4, 8, 1024])
        a = AnalyticOracle([[], []])
        self.assertTrue((a.scores == 0).all())
        b = AnalyticOracle([[.5], [0.]])
        result, = search(b, 8, [200], np.random.default_rng(3))
        self.assertTrue((result.queries == 1).all())
        for invalid in ([], [0], [12, 4], [4, 4], [1.5]):
            with self.assertRaises(ValueError):
                search(a, 2, invalid, np.random.default_rng(2))
        for s in ([-1], [np.inf], [np.nan]):
            with self.assertRaises(ValueError):
                AnalyticOracle([s])

    def test_classical_control(self):
        self.assertAlmostEqual(random_hit(10, 1, 3), .3)
        self.assertAlmostEqual(random_hit(10, 2, 3), 1 - 56/120)
        self.assertEqual(random_hit(5, 1, 6), 1)
        self.assertEqual(random_hit(2, 0, 2), 0)


class OriginalModels(unittest.TestCase):
    def test_states_and_ties(self):
        model, pairs, refs, _ = read_case('week_19')
        i = pairs.index((132, 135, 3))
        edges, values = model.score(132, 135)
        validate_pair(model, pairs[i], refs[i], values)
        winners = edges.destination[values == values.max()]
        self.assertGreater(len(set(winners)), 1)
        self.assertEqual(winners[0], 7138371836)
        self.assertEqual(unpack(11, [2, 2, 3]), [1, 1, 2])

    def test_absence_and_zero_score(self):
        m = SparseModel(INPUT / 'week_19.json.gz')
        e, w = m.score(519, 152)
        self.assertEqual(len(e), 1996)
        self.assertTrue((w == 0).all())
        self.assertEqual(len(m.score(0, 9999)[0]), 0)
        self.assertTrue((m.score(9999, 152)[1] == 0).all())

    def test_full_two_load_replay(self):
        model, pairs, refs, _ = read_case('paper_02')
        self.assertEqual(len(pairs), 6863)
        count = 0
        for pair, ref in zip(pairs, refs, strict=True):
            _, scores = model.score(*pair[:2])
            validate_pair(model, pair, ref, scores)
            count += pair[2] * np.count_nonzero(scores)
        self.assertEqual(count, 664957)


if __name__ == '__main__':
    unittest.main()
