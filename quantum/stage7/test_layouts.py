"""Test the read boundary, output words, phase, cleanup and classical controls."""
import unittest

import numpy as np

from layouts import LAYOUTS,SEED,banked,fit,make_layout,problem,xor_tree
from benchmark import compare,run_search
from factors import expand,flip,minimum,path
from gates import Circuit,execute
from refresh import changes,real
from replay_frontier import phase_costs
from resident import fixed,replay
from run import phase_stats,verify_score
from verify import operands


class LayoutTests(unittest.TestCase):
    def check(self,a,b,layouts=LAYOUTS,all_old=False):
        p = problem(a,b)
        read,costs = phase_costs(p)
        for name in layouts:
            make = make_layout(name)
            clean,words,support = verify_score(p,make)
            operands(p,clean)
            np.testing.assert_array_equal(words[support],a+b)
            for old in range(p.size) if all_old else {0,len(a)-1,p.size-1}:
                c = make(p,old)
                operands(p,c)
                np.testing.assert_array_equal(execute(c),p.better_mask(old))
                s = phase_stats(c)
                self.assertEqual(s['cx_equivalent'],costs[old]-read+s['rom_cx_equivalent'])

    def test_zero_and_constant(self):
        for n in (1,2,7,16):
            self.check(np.zeros(n,np.int64),np.zeros(n,np.int64))

    def test_every_incumbent(self):
        self.check(np.array([7,1,0,2,4]),np.array([0,4,5,6,1]),all_old=True)

    def test_random(self):
        rng = np.random.default_rng(SEED)
        for n in (3,6,9,29,32,60,65,121):
            a,b = rng.integers(0,2**26,(2,n))
            self.check(a,b)

    def test_partial_fit(self):
        a = np.arange(71)*4
        b = np.arange(71)[::-1]*3
        a[5] += 1
        self.assertIsNone(fit(a))
        self.assertIsNotNone(fit(b))
        for x,y in ((a,b),(b,a)):
            self.check(x,y,('structured','partials'))

    def test_signed_deltas_and_padding(self):
        # Extrapolated invalid entries can be negative and must remain unmarked.
        a = 62-np.arange(63)
        b = 4*np.arange(63)
        self.check(a,b,('structured','partials'),True)

    def test_compact_arithmetic(self):
        d = (-8,0,15,-1,2,7,-16,0,4,2,0)
        a = expand(25,d)
        b = expand(41,tuple(reversed(d)))
        self.check(a,b,('structured','partials'))

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            make_layout('unknown')
        with self.assertRaises(ValueError):
            fit([])
        with self.assertRaises(ValueError):
            banked(Circuit(),(),(0,),[1,2],(),bits=0)
        with self.assertRaises(ValueError):
            xor_tree(Circuit(),(),(0,),[2],())

    def test_replay(self):
        a = np.arange(23)*2
        b = np.arange(23)[::-1]*3
        result = compare(a,b,'test',None,trials=16)
        p = problem(a,b)
        read,cost = phase_costs(p)
        for row in result:
            direct = run_search(p,len(a),cost-read+row['read_cx'],16)
            self.assertEqual(row['mean_cx'],direct['mean_cx'])
            self.assertEqual(row['sample_winner'],result[0]['sample_winner'])


class ModelTests(unittest.TestCase):
    def test_fit_exact(self):
        a = expand(20,(-13,2,0,5))
        self.assertEqual(fit(a),(20,(-13,2,0,5)))
        a[-1] += 1
        self.assertIsNone(fit(a))

    def test_factor_minimum(self):
        x = (37,(-3,4,-7,0))
        y = (12,(3,2,1,0))
        for j in range(16):
            values = expand(*x)+expand(*y)[j^np.arange(16)]
            self.assertEqual(minimum(x,flip(y,j)),(values.min(),values.argmin()))

    def test_hidden_markov_path(self):
        records,states,score = path(256)
        self.assertEqual(states,[0,1,33,33,33,33,37,37])
        self.assertEqual(score,1628578385)
        self.assertEqual(sum(r[-2] for r in records),704)
        self.assertTrue(all(fit(a) and fit(b) for _,_,a,b,_,_ in records))

    def test_mixed(self):
        records,_,_ = path(256,True)
        self.assertIsNone(fit(records[0][2]))
        self.assertTrue(all(fit(r[3]) for r in records))

    def test_refresh_accounting(self):
        self.assertEqual(changes(np.array([2,3,8]),np.array([2,0,4])),(2,4))
        self.assertEqual(changes(np.array([2,3,8]),None),(3,4))
        result = real('paper_02',starts=3)
        self.assertEqual(result['static_keys']+result['repeats'],result['eligible'])
        self.assertLessEqual(result['changed_rows'],result['repeats'])

    def test_writable(self):
        a = np.array([0,3,1,2,4])
        b = a[::-1]
        result = replay('test',[(1,0,a,b,0,2),(2,0,b,a,0,2),(3,0,b,a,0,2)])
        self.assertEqual(result[2]['writes_x'],0)
        self.assertEqual(result[1]['writes_x'],2*changes(a,b)[1])
        self.assertEqual(result[1]['read_cx'],2*(7*7+6*64*5+5))

    def test_overflow(self):
        p = fixed(np.array([2**32-1]),np.array([1]))
        with self.assertRaises(OverflowError):
            _ = p.work_bits


if __name__=='__main__':
    unittest.main()
