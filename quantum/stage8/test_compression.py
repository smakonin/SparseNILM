"""Rounding, stable optima, real meters, gates and propagation controls."""
from functools import lru_cache
from itertools import product
import unittest

import numpy as np

from codec8 import (BITS, CASES, PRECISIONS, Decoder, candidates, compress,
                    encoded, make_layout, refine, stream)
from experiment import SEED
from encoding import load
from gates import execute
from packed_cost import costs,check
from paths8 import walk
from trellis import exact
from truth import decode,load_truth,measures
from run import verify_score


@lru_cache
def data(case,x,y):
    return candidates(load(case)[0],x,y)


class PrecisionTests(unittest.TestCase):
    def test_round_half_up(self):
        x = np.array([0,1,2,3,4,5,6,7,8])
        np.testing.assert_array_equal(compress(x,22),[0,0,1,1,1,1,2,2,2])
        np.testing.assert_array_equal(compress(x,24),x)
        self.assertEqual(compress(1<<24,0),1)
        for f in (-1,25):
            with self.assertRaises(ValueError):
                compress(x,f)

    def test_double_rounding_is_explicit(self):
        for f in PRECISIONS:
            x = np.arange(50001)
            unit = 1<<(BITS-f)
            residual = compress(x,f)*unit-x
            self.assertLessEqual(int(residual.max()),unit/2)
            self.assertGreater(int(residual.min()),-unit/2)

    def test_shortlist_exact_ties(self):
        for a,b,c,d in product(range(8),repeat=4):
            x,y = np.array([a,b]),np.array([c,d])
            z = compress(x,22)+compress(y,22)
            self.assertEqual(refine(x,y,z)[0],int((x+y).argmin()))
            self.assertTrue(np.all(z[x+y==(x+y).min()]<=z.min()+1))

    def test_tie_screen_is_needed(self):
        x,y = np.array([1,2]),np.array([1,0])
        z = compress(x,22)+compress(y,22)
        self.assertEqual(z.tolist(),[0,1])
        self.assertEqual((x+y).tolist(),[2,2])
        self.assertEqual(refine(x,y,z),(0,2))

    def test_real_one_ulp_split(self):
        a,b,dst,original = data('paper_15',133,147)
        first = int((a+b).argmin())
        best = int(original.argmax())
        self.assertEqual((first,best),(116,472))
        self.assertEqual(original[best]-original[first],np.spacing(original[first]))
        self.assertEqual((a+b)[first],(a+b)[best])
        for f,want in ((12,21760531),(21,113333262),(22,21760531)):
            self.assertEqual(dst[(compress(a,f)+compress(b,f)).argmin()],want)

    def test_real_reversed_split(self):
        a,b,dst,original = data('paper_19',138,138)
        self.assertEqual(original[444],original[652])
        self.assertEqual((a+b)[444]-(a+b)[652],1)
        self.assertNotEqual(dst[444],dst[652])

    def test_support_empty(self):
        m,_ = load('week_10')
        obs = stream('week_10')
        seen = set()
        for x,y in zip(obs,obs[1:]):
            if (x,y) in seen:
                continue
            seen.add((x,y))
            if not m.score(x,y)[1].any():
                self.assertTrue(all(len(v)==0 for v in candidates(m,x,y)))
                break
        else:
            self.fail('Expected unsupported pair')


class GateTests(unittest.TestCase):
    def test_counted_vs_materialized(self):
        rng = np.random.default_rng(SEED)
        for n in (1,2,3,4,5,7,8,9,16,23,33,60,67,128):
            a,b = rng.integers(0,1<<30,(2,4,n))
            a[0] = b[0] = 0
            a[1] = 1
            b[1] = 2
            for x,y,e in zip(a,b,zip(*costs(a,b)),strict=True):
                check(x,y,24,expected=e)

    def test_invalid_count_input(self):
        for x in (np.array([[-1]]),np.array([[1<<31]]),np.empty((2,0))):
            with self.assertRaises(ValueError):
                costs(x,x)

    def test_all_incumbents(self):
        a,b,_,_ = data('paper_02',58,60)
        for f in (0,8,12,18,21,24):
            p = encoded(compress(a,f),compress(b,f),f)
            self.assertEqual(p.spec.frac,f)
            for name in ('packed','row'):
                make = make_layout(name)
                verify_score(p,make)
                for i in range(p.size):
                    np.testing.assert_array_equal(execute(make(p,i)),p.better_mask(i))

    def test_large_real_program(self):
        a,b,_,_ = data('week_19',58,60)
        self.assertEqual(len(a),2434)
        for f,n in [(12,79),(24,115)]:
            x,y = compress(a,f),compress(b,f)
            _,_,qubits = check(x,y,f,expected=[z[0] for z in costs(x[None,:],y[None,:])])
            self.assertEqual(qubits,n)


class AccuracyTests(unittest.TestCase):
    def test_alignment_and_units(self):
        for scope in ('paper','week'):
            case = scope+'_19'
            truth = load_truth(case)
            self.assertEqual(truth.shape,(CASES[case]['pairs'],19))
            np.testing.assert_array_equal(truth.sum(axis=1),stream(case)[1:])
        self.assertEqual(load_truth('paper_02')[0].tolist(),[1,394])

    def test_radices(self):
        np.testing.assert_array_equal(decode([0,3,4,11],[2,3,2]),
                                      [[0,0,0],[0,1,1],[0,2,0],[1,2,1]])
        with self.assertRaises(ValueError):
            decode([12],[2,3,2])

    def test_small_metrics(self):
        model = dict(Km=[3],labels=['a'],bin_peaks=[[0,10,20]])
        true = np.array([[0],[10],[20],[0]])
        hidden = true//10
        pooled,load = measures(model,true,hidden,[0,2,0,1],hidden)
        self.assertEqual(load['changed'],3)
        self.assertEqual(pooled['f1'],.5)
        self.assertAlmostEqual(load['fs_f1'],1/3)
        self.assertAlmostEqual(load['disagg'],1/3)
        self.assertEqual(load['mae_A'],1.)

    def test_path_reference(self):
        for case in ('week_05','paper_15'):
            d = Decoder(case)
            obs = stream(case)
            for i in (0,5,28):
                w = d.build(obs[i:i+8])
                path,back,(a,b) = walk(w,BITS,0)
                self.assertEqual(path,exact(w)[0])
                self.assertEqual(len(back),7)
                self.assertEqual(len(b),w.layers[0].count.max())
                self.assertEqual(len(a),len(b))


if __name__=='__main__':
    unittest.main()
