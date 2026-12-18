"""Exhaustive small arithmetic tests and real SparseNILM regressions."""
from fractions import Fraction
import unittest

import numpy as np

from encoding import Problem, Spec, load, prepare
from gates import Circuit, add, basis, bits, compile_oracle, execute, mark_less, multiply, rom
from run import simulate, verify_score


def read(wires, register, size):
    return sum(bits(wires[q], size).astype(np.int64) << i for i,q in enumerate(register))


class PrimitiveTests(unittest.TestCase):
    def test_add(self):
        for n in range(1, 7):
            c = Circuit()
            a, b = c.alloc('a', n), c.alloc('b', n)
            carry, high = c.alloc('extra', 2)
            add(c,a,b,carry,high)
            wires, phase = basis(c, 2*n)
            self.assertEqual((wires[carry],phase),(0,0))
            size = 1 << (2*n)
            ids = np.arange(size)
            np.testing.assert_array_equal(read(wires,a,size),ids % (1<<n))
            np.testing.assert_array_equal(read(wires,b+(high,),size),ids % (1<<n) + (ids >> n))

    def test_multiply(self):
        for m in range(1,5):
            for n in range(1,5):
                c = Circuit()
                a,b=c.alloc('a',m),c.alloc('b',n)
                result, tmp=c.alloc('result',n+m),c.alloc('tmp',n+1)
                multiply(c,a,b,result,tmp)
                wires, phase=basis(c,m+n)
                size=1<<(m+n)
                ids=np.arange(size)
                np.testing.assert_array_equal(read(wires,a+b,size),ids)
                np.testing.assert_array_equal(read(wires,result,size),(ids%(1<<m))*(ids>>m))
                self.assertFalse(phase or any(wires[q] for q in tmp))

    def test_compare(self):
        for n in range(1,8):
            for constant in range(1<<n):
                c=Circuit()
                key=c.alloc('key',n)
                valid=c.alloc('valid',1)[0]
                tmp=c.alloc('tmp',n)
                mark_less(c,key,constant,valid,tmp)
                wires,phase=basis(c,n+1)
                self.assertEqual(phase,((1<<constant)-1) << (1<<n))
                self.assertFalse(any(wires[q] for q in tmp))
                size=1<<(n+1)
                np.testing.assert_array_equal(read(wires,key+(valid,),size),np.arange(size))

    def test_rom_xor(self):
        c=Circuit()
        addr,data,tmp=c.alloc('a',3),c.alloc('b',3),c.alloc('aux',2)
        table=[5,0,6,1,7]
        rom(c,addr,data,table,tmp)
        wires,phase=basis(c,6)
        ids=np.arange(64)
        np.testing.assert_array_equal(read(wires,addr,64),ids%8)
        np.testing.assert_array_equal(read(wires,data,64),np.array(table+[0]*3)[ids%8]^(ids>>3))
        self.assertFalse(phase or any(wires[q] for q in tmp))
        with self.assertRaises(ValueError):
            rom(c, addr, data, [8], tmp)


class OracleTests(unittest.TestCase):
    def check_thresholds(self, p):
        _, words, support = verify_score(p)
        for old in range(p.size):
            mask = execute(compile_oracle(p,old))
            expected = []
            sign = 1 if p.spec.mode == 'log' else -1
            for i in range(p.size):
                expected.append(support[i] and (not support[old] or
                    (sign*words[i],i)<(sign*words[old],old)))
            np.testing.assert_array_equal(mask,expected)

    def test_ties_padding_and_bad_left(self):
        for spec in (Spec(),Spec('product',32,0)):
            for seed in range(8):
                rng=np.random.default_rng(seed)
                p=Problem(spec,np.array([1,2,1,3,4]),np.array([4,5,4,6,7]),
                          np.array([0,8,rng.integers(1,8),0,5]),np.array([0,1,1,0,1],bool))
                self.check_thresholds(p)

    def test_zero_cost_and_invalid(self):
        p=Problem(Spec('log',0,0), np.array([1,2,1]),np.zeros(3,int),
                  np.zeros(3,int),np.array([0,1,0],bool))
        self.check_thresholds(p)
        np.testing.assert_array_equal(execute(compile_oracle(p,2)),[True,False,False,False])

    def test_no_edges(self):
        m,n=load('week_02')
        p=prepare(m,n,10000,10000)
        self.check_thresholds(p)
        self.assertFalse(p.at(0)[1])

    def test_unsupported_search(self):
        model, n = load('week_19')
        for x, y in [(519, 152), (10000, 10000)]:
            report, _ = simulate(model, n, x, y, Spec(), 20261217, 16)
            self.assertIsNone(report['selected'])
            self.assertIsNone(report['quantized_optimum'])
            self.assertIsNone(report['original_optimum'])
            self.assertEqual(report['valid'], 0)

    def test_empirical_tie(self):
        m,n=load('paper_15')
        e,w=m.score(133,147)
        p=prepare(m,n,133,147)
        _,words,valid=verify_score(p)
        self.assertTrue(valid[379] and valid[1750])
        self.assertEqual(words[379],words[1750])
        self.assertEqual(w[1750],np.nextafter(w[379],np.inf))
        left=dict(zip(*m.left[133]))
        for k in (379,1750):
            score=(Fraction(round(left[e.source[k]]*n),n)
                   * Fraction(float(e.transition[k])).limit_denominator(n)
                   * Fraction(float(e.emission[k])).limit_denominator(n))
            self.assertEqual(score,Fraction(1,3278400))
        self.assertTrue(execute(compile_oracle(p,1750))[379])

    def test_small_real_thresholds(self):
        m,n=load('week_02')
        for spec in (Spec(), Spec('product',32,0)):
            self.check_thresholds(prepare(m,n,530,574,spec))

    def test_real_large_address(self):
        m,n=load('week_19')
        p=prepare(m,n,58,60)
        _,w,v=verify_score(p)
        self.assertEqual((p.size,int(v.sum())),(8192,2434))
        self.assertEqual(int(np.flatnonzero(v)[w[v].argmin()]),6420)
        mask=execute(compile_oracle(p,2))
        self.assertEqual(int(mask.sum()),267)
        np.testing.assert_array_equal(mask,p.better_mask(2))

    def test_search(self):
        m,n=load('paper_19')
        report, trace=simulate(m,n,607,607,Spec(),20261217,16)
        self.assertTrue(report['search_matches_quantized'])
        self.assertEqual(report['selected'], report['original_optimum'])
        self.assertEqual(report['checks'], len(trace))
        self.assertEqual(report['phases'], sum(r[1] for r in trace))
        self.assertLessEqual(report['queries'],report['budget'])


if __name__ == '__main__':
    unittest.main()
