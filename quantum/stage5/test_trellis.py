"""Regression tests for sparse paths, analytic ranks and reversible decoding."""
import unittest

import numpy as np

from streams import stream
from trellis import (Decoder, Layer, Window, exact, final_candidates, path_count,
                     problem, winners, compiler)
from circuits import decode
from controls import optimized
from paths import enumerate_words
from simulate import Ranked, choose, draws, propagate
from qsv import AnalyticOracle, search
from gates import execute


def layer(sources, destinations, counts, costs):
    counts = np.asarray(counts)
    costs = np.asarray(costs)
    return Layer(np.array(sources),np.array(destinations),np.cumsum(counts)-counts,counts,
                 costs,costs.astype(float),np.arange(len(sources)))


class SparseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.decoder = Decoder('week_19')
        cls.obs = stream('week_19')

    def test_streams(self):
        self.assertEqual(len(self.obs),10081)
        self.assertEqual(len(stream('paper_02')),52001)
        self.assertEqual(self.obs[:8],(58,58,58,58,58,58,60,66))

    def test_unsupported_then_valid(self):
        d = self.decoder
        self.assertIsNone(d.build((58,9999,58)))
        self.assertIsNone(d.build((9999,58)))
        self.assertIsNone(d.build((519,152)))
        self.assertTrue(d.build((58,60)))
        self.assertTrue((d.index==-1).all())
        with self.assertRaises(ValueError):
            d.build([58])

    def test_stable_minimum(self):
        s = layer([0,1,2,0,1],[1,2],[3,2],[2,1,1,0,0])
        np.testing.assert_array_equal(winners(s.b,s),[1,3])

    def test_cannot_prune_across_states(self):
        # The best first step leads to a much worse final transition.
        a = layer([0,0],[0,1],[1,1],[1,2])
        b = layer([0,1],[0],[2],[100,1])
        w = Window(np.array([0]),np.array([0]),np.array([0.]),[a,b],4,4)
        path,cost,prefix = exact(w)
        self.assertEqual((path,cost),([0,1,0],3))
        self.assertEqual(optimized(w),path)
        self.assertEqual(path_count(w),2)
        np.testing.assert_array_equal(enumerate_words(w),[101,3])
        self.assertIn(1,final_candidates(w,prefix))

    def test_sparse_count_and_trim(self):
        w = self.decoder.build(self.obs[:8])
        untrimmed = self.decoder.build(self.obs[:8],False)
        self.assertEqual((path_count(w),w.work),(14443079710,16990))
        self.assertEqual(path_count(w),path_count(untrimmed))
        self.assertLessEqual(w.work,untrimmed.work)
        self.assertEqual(w.states(self.decoder.model,exact(w)[0]),
                         untrimmed.states(self.decoder.model,exact(untrimmed)[0]))
        self.assertEqual(len(final_candidates(w,exact(w)[2])),4)
        with self.assertRaises(ValueError):
            enumerate_words(w)

    def test_original_pair(self):
        w = self.decoder.build((58,60))
        path = exact(w)[0]
        self.assertEqual(w.states(self.decoder.model,path),[534895856,534895856])
        self.assertEqual(w.work,2434)

    def test_exhaustive_short_paths(self):
        d = Decoder('week_02')
        for n in range(2,7):
            for start in (0,15,100,4300):
                w = d.build(self.obs[start:start+n])
                if w is None:
                    continue
                costs = enumerate_words(w)
                self.assertEqual(len(costs),path_count(w))
                self.assertEqual(min(costs),exact(w)[1])
                self.assertEqual(optimized(w),exact(w)[0])

    def test_long_window_no_overflow(self):
        w = self.decoder.build(self.obs[:128])
        path,cost,prefix = exact(w)
        self.assertEqual(len(path),128)
        self.assertGreater(cost,2**32)
        self.assertTrue(np.isfinite(path_count(w)))
        self.assertEqual(exact(w,True)[0][-1],path[-1])


class SearchTests(unittest.TestCase):
    def test_rank_distribution_implementation(self):
        # Canonically ordered live scores, followed by equally invalid padding.
        for width in (2,4,8,16):
            live = np.array([width,max(1,width-1),width//2+1])
            scores = np.maximum(live[:,None]-np.arange(width),0)
            got = search(Ranked(live,width),128,[2,4,16,64],np.random.default_rng(71))
            want = search(AnalyticOracle(scores),128,[2,4,16,64],np.random.default_rng(71))
            for a,b in zip(got,want,strict=True):
                np.testing.assert_array_equal(a.address,b.address)
                np.testing.assert_array_equal(a.phases,b.phases)
                np.testing.assert_array_equal(a.checks,b.checks)

    def test_segmented_ranks(self):
        rng = np.random.default_rng(91)
        for _ in range(30):
            counts = rng.integers(1,20,size=12)
            first = np.cumsum(counts)-counts
            values = rng.integers(0,5,(int(counts.sum()),14))
            ranks = rng.integers(-1,counts[:,None],size=(len(counts),14))
            got = choose(values,first,counts,ranks)
            for j,(i,k) in enumerate(zip(first,counts)):
                order = np.argsort(values[i:i+k],axis=0,kind='stable')
                want = np.where(ranks[j]<0,0,order[ranks[j],np.arange(14)])+i
                np.testing.assert_array_equal(got[j],want)

    def test_error_propagation(self):
        # A suboptimal predecessor changes the final winning state.
        first = layer([0,1,1],[0,1],[2,1],[0,9,5])
        last = layer([0,1],[0,1],[1,1],[0,0])
        w = Window(np.array([0,1]),np.zeros(2,int),np.zeros(2),[first,last],5,5)
        paths,costs = propagate(w,np.array([[0,1],[0,0],[0,0]]))
        np.testing.assert_array_equal(costs,[0,5])
        np.testing.assert_array_equal(paths,[[0,1],[0,1],[0,1]])

    def test_rank_bounds_and_singletons(self):
        n = np.array([1,2,3,4,7,19])
        ranks,phases,checks = draws(n,128,np.random.default_rng(42))
        self.assertTrue((ranks<n[:,None]).all() and (ranks>=-1).all())
        self.assertTrue((checks[:,0]==1).all() and (phases[:,0]==0).all())

    def test_gate_decoding(self):
        d = Decoder('week_02')
        w = d.build(stream('week_02')[:8])
        for mode in ('all','terminal','filtered'):
            result,path,steps,a,b,_ = decode(w,mode)
            self.assertEqual(path,exact(w)[0])
            self.assertEqual(sum(r['cx'] for r in steps),result['cx'])
            p = problem(a,b)
            np.testing.assert_array_equal(execute(compiler('packed')(p,0)),p.better_mask(0))
            if mode=='all':
                self.assertEqual((result['cx'],result['query_proxy']),(436478,823))


if __name__ == '__main__':
    unittest.main()
