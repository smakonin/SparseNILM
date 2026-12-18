"""Independent checks of the rank equations, HMM generation and path controls."""
from functools import lru_cache
import math
import unittest

import numpy as np

from boundary import cap, intervals, upper, use_search
from decode import reference, run_path, traceback
from expectation import solve
from pruning import survivors
from real import graph, merged
from aggregate import random_switch
from synthetic import Balanced
from trellis import Decoder, compiler, problem, reduce_ids
from replay_frontier import phase_costs
from run import phase_stats, verify_score
from gates import execute


def direct(n, factor):
    """Slow, independent recursion. Explicitly average over all better ranks."""
    width = 1<<(n-1).bit_length()
    @lru_cache(None)
    def recurse(rank,m,left):
        q = fail = 0.
        for j in range(math.ceil(m)):
            if left < j+1:
                q += int(rank>=n)
                fail += int(rank>0)
                continue
            p = math.sin((2*j+1)*math.asin(math.sqrt(rank/width)))**2
            a,b = recurse(rank,min(math.sqrt(width),1.2*m),left-j-1)
            q += j+1+(1-p)*a
            fail += (1-p)*b
            for candidate in range(rank):
                a,b = recurse(candidate,1.,left-j-1)
                q += p*a/rank
                fail += p*b/rank
        return q/math.ceil(m),fail/math.ceil(m)
    values = [recurse(min(r,n),1.,cap(n,factor)-1) for r in range(width)]
    return np.mean(values,axis=0)+[1.,0.]


class BoundaryTests(unittest.TestCase):
    def test_policy(self):
        self.assertEqual(intervals(16,4096),[(365,512),(514,4096)])
        for c in (4,8,12,16,24,32):
            allowed = intervals(c,10000)
            for n in range(1,10001):
                self.assertEqual(use_search(n,c),any(a<=n<=b for a,b in allowed))

    def test_spent_fallback(self):
        for width in (2,4,8,16):
            for r in solve(width,(1,2,4)):
                mean,fail = direct(r['n'],r['factor'])
                self.assertAlmostEqual(mean,r['queries'],places=11)
                self.assertAlmostEqual(fail,r['error_upper'],places=11)

    def test_boundary_precision(self):
        values = {r['n']:r for r in solve(256,(16,))}
        self.assertAlmostEqual(values[251]['queries'],251.000010232765,places=8)
        self.assertGreater(values[251]['queries'],251.)
        self.assertLess(values[252]['queries'],252.)

    def test_binomial(self):
        self.assertAlmostEqual((1-upper(0,100))**100,0.05)
        self.assertEqual(upper(100,100),1.)
        for k in range(1,13):
            p = upper(k,15)
            self.assertAlmostEqual(sum(math.comb(15,i)*p**i*(1-p)**(15-i)
                                       for i in range(k+1)),0.05)
        with self.assertRaises(ValueError):
            upper(-1,4)

    def test_accuracy(self):
        for w in (4,8,16,64):
            rows = solve(w,thresholds=(.01,.001))
            self.assertEqual(len(rows),w)
            self.assertTrue(all(r['error_upper']<=r['target'] for r in rows))

    def test_unbalanced_support(self):
        self.assertEqual(random_switch(1024,512,1024),1.)
        self.assertEqual(random_switch(1024,513,1024),0.)
        # Sampling 365 of 366 states, 365 live. All must be live to qualify.
        self.assertAlmostEqual(random_switch(366,365,365),1/366)


class ModelTests(unittest.TestCase):
    def test_coarse_real(self):
        d = Decoder('week_02')
        incoming,degrees = graph('week_02',d.model)
        self.assertEqual(degrees.max(),11)
        uninformative = merged(d,incoming,max(d.model.left)+1)
        self.assertEqual(len(uninformative.initial),1)
        w = uninformative.build((0,0,0,0))
        self.assertEqual(max(max(layer.count) for layer in w.layers),11)
        same = merged(d,incoming,1)
        obs = (58,60,66,60)
        self.assertEqual(d.build(obs).work,same.build(obs).work)

    def test_stochastic_and_nested(self):
        a,b = Balanced(128,64,2,9),Balanced(128,64,8,9)
        np.testing.assert_array_equal(a.transition,b.transition)
        np.testing.assert_allclose(a.transition.sum(axis=1),1.)
        self.assertAlmostEqual(b.prior.sum(),1.)
        for m in (a,b):
            for step in range(7):
                src,cost = m.layer(step)
                self.assertEqual(src.shape,(m.m,m.live))
                self.assertEqual(src.shape,cost.shape)
                self.assertTrue((np.bincount(src.ravel())==m.live).all())
                self.assertTrue((np.diff(np.sort(src,axis=1),axis=1)>0).all())
                for j in (0,1):
                    dest = j*m.bins+m.obs[step+1]
                    for k,i in enumerate(src[j]):
                        origin = i*m.bins+m.obs[step]
                        h = (dest-int(origin))*pow(37,-1,m.size)%m.size
                        self.assertLess(h,m.degree)
                        self.assertEqual(cost[j,k],round(-math.log2(m.transition[origin,h])*(1<<24)))

    def test_invalid_graph(self):
        for graph_args in [(3,2,1),(16,18,2),(32,3,4)]:
            with self.assertRaises(ValueError):
                Balanced(*graph_args,9)

    def test_rank_paths(self):
        m = Balanced(32,16,4,100)
        ref = reference(m)
        expected = traceback(ref[0][-1],ref[1])
        rank = np.zeros((6,m.m),int)
        self.assertEqual(run_path(m,ref,rank)[0],expected)
        rng = np.random.default_rng(5)
        for _ in range(30):
            rank = rng.integers(-1,m.live,size=(6,m.m))
            prev = m.initial
            history = []
            for t in range(7):
                src,b = m.layer(t)
                values = prev[src]+b
                order = np.argsort(values,axis=1,kind='stable')
                winner = order[:,0] if t==6 else np.where(rank[t]<0,0,order[np.arange(m.m),rank[t]])
                prev = values[np.arange(m.m),winner]
                history.append(src[np.arange(m.m),winner])
            self.assertEqual(run_path(m,ref,rank),(traceback(prev,history),int(prev.min())))

    def test_prune_vs_stage4(self):
        rng = np.random.default_rng(15)
        a,b = rng.integers(0,16,size=(2,50,27))
        mask = survivors(a,b)
        for x,y,live in zip(a,b,mask):
            p = problem(x,y)
            np.testing.assert_array_equal(np.flatnonzero(live),reduce_ids(p,'frontier'))
            self.assertTrue(live[(x+y)==(x+y).min()].all())

    def test_gate_accounting(self):
        p = problem(*Balanced(512,365,1,19).lists(3,0))
        make = compiler('packed')
        verify_score(p,make)
        read,cost = phase_costs(p)
        for old in (0,35,364,511):
            circuit = make(p,old)
            stats = phase_stats(circuit)
            self.assertEqual(read,stats['rom_cx_equivalent'])
            self.assertEqual(cost[old],stats['cx_equivalent'])
            np.testing.assert_array_equal(execute(circuit),p.better_mask(old))


if __name__=='__main__':
    unittest.main()
