"""Decoder, reduction, cost and end-to-end regression tests."""
import unittest

import numpy as np

from access import (FIXED, METHODS, REDUCED, Column, FrontierIndex, Problem, Spec, block4,
                    compiler, load, load_left, optimum, prepare, reduce_ids, subset, unary)
from compare import measure
from gates import Circuit, basis, bits, execute
from replay_frontier import Meter, phase_costs
from run import phase_stats, verify_score
from qsv import search


def unsigned(wires, register, size):
    return sum(bits(wires[q], size).astype(np.int64) << k for k,q in enumerate(register))


def problem(left, right, guard=2):
    return Problem(Spec('log', 4, guard), np.arange(1,len(right)+1), np.array(right),
                   np.array([0]+left), np.array([False]+[True]*len(left)))


class DecoderTests(unittest.TestCase):
    def test_unary_arbitrary_target(self):
        rng = np.random.default_rng(417)
        for n in range(6):
            size = 1 << n
            rows = [[], [5]*size, list(rng.integers(8, size=size)),
                    [3]*(size//2), list(rng.integers(8, size=max(0,size-1)))]
            for table in rows:
                c = Circuit()
                addr, data = c.alloc('address', n), c.alloc('data', 3)
                aux = c.alloc('scratch', max(n-1,0))
                unary(c, addr, data, table, aux)
                wires, phase = basis(c, n+3)
                inputs = np.arange(size*8)
                expected = np.array(table+[0]*(size-len(table)), np.int64)[inputs % size]
                np.testing.assert_array_equal(unsigned(wires, addr, size*8), inputs % size)
                np.testing.assert_array_equal(unsigned(wires, data, size*8), expected ^ (inputs >> n))
                self.assertFalse(phase or any(wires[q] for q in aux))

    def test_block_route_and_undo(self):
        for n in range(6):
            c = Circuit()
            size = 1 << n
            addr, data = c.alloc('address', n), c.alloc('data', 5)
            tmp = c.alloc('scratch', n)
            table = [i ^ 13 for i in range(max(1,size-1))]
            block4(c, addr, data, table, tmp)
            wires, phase = basis(c)
            np.testing.assert_array_equal(unsigned(wires,data,size), table+[0]*(size-len(table)))
            c.undo(0)
            self.assertFalse(phase or execute(c).any())

    def test_reject_overflow(self):
        for read in (unary, block4):
            for bad in ([16], [-1], [0,1,2]):
                c = Circuit()
                with self.assertRaises(ValueError):
                    read(c, c.alloc('address',1), c.alloc('data',4), bad, ())


class FilterTests(unittest.TestCase):
    def test_guard_boundary(self):
        # The earlier edge is worse by three fine units but wins the rounded tie.
        p = problem([0,0,0], [7,4,8])
        for method in ('group', 'frontier'):
            np.testing.assert_array_equal(reduce_ids(p, method), [0,1])
        self.assertEqual(optimum(p), 0)
        p.source[:] = 1
        for method in ('source','group','frontier'):
            np.testing.assert_array_equal(reduce_ids(p,method), [0,1])

    def test_random_tied_sets(self):
        rng = np.random.default_rng(94)
        for guard in (0,1,4,8):
            for _ in range(100):
                p = Problem(Spec('log',4,guard), rng.integers(1,8,21), rng.integers(0,65,21),
                            np.r_[0,rng.integers(0,18,7)], np.r_[False,rng.integers(2,size=7)>0])
                words, good = p.reference()
                live = np.flatnonzero(good)
                best = live[words[live] == words[live].min()] if len(live) else live
                for method in REDUCED:
                    ids = reduce_ids(p,method)
                    self.assertTrue(np.all(good[ids]) and np.all(np.diff(ids)>0))
                    actual = ids[words[ids] == words[ids].min()] if len(ids) else ids
                    np.testing.assert_array_equal(actual, best)

    def test_real_join(self):
        m,n = load('week_19')
        costs, ok = np.zeros(len(m.states), np.int64), np.zeros(len(m.states), bool)
        col = Column.build(m,60,n)
        load_left(m,58,n,costs,ok)
        p = col.bind(costs,ok)
        ids = reduce_ids(p, 'frontier', col.by_source)
        self.assertEqual([len(reduce_ids(p,k)) for k in REDUCED], [2434,498,54,9])
        self.assertEqual(ids[optimum(subset(p,ids))],6420)
        load_left(m,10000,n,costs,ok)
        self.assertEqual(len(reduce_ids(col.bind(costs,ok),'frontier')), 0)

    def test_reusable_index(self):
        model,n = load('week_19')
        index = FrontierIndex(model, n, [60,152])
        for x,y in [(58,60), (519,152), (10000,60), (60,60), (58,60)]:
            base = prepare(model,n,x,y)
            expected = reduce_ids(base,'frontier')
            ids,p = index.problem(x,y)
            np.testing.assert_array_equal(ids,expected)
            np.testing.assert_array_equal(index.candidates(x,y),expected)
            self.assertEqual(index.scan(x,y),optimum(base))
            self.assertTrue(np.all(index.scratch == index.missing))
            direct = subset(base,expected)
            for old in (None,0):
                make = compiler('frontier')
                self.assertEqual(make(direct,old).ops,make(p,old).ops)

    def test_historical_rounding(self):
        m,n = load('paper_15')
        p = prepare(m,n,133,147)
        for name in REDUCED:
            ids = reduce_ids(p,name)
            self.assertTrue({379,1750}.issubset(set(ids)))
            self.assertEqual(ids[optimum(subset(p,ids))],379)


class OracleTests(unittest.TestCase):
    def test_thresholds_and_padding(self):
        for p in (problem([0,1,1,2,5],[0,2,3,4,0]), problem([3],[1]),
                  prepare(*load('week_02'),530,574), prepare(*load('week_02'),9999,9999)):
            for mode in METHODS:
                q = subset(p,reduce_ids(p,mode))
                make = compiler(mode)
                verify_score(q,make)
                for old in range(q.size):
                    np.testing.assert_array_equal(execute(make(q,old)),q.better_mask(old))

    def test_resource_formula_and_trace(self):
        p = prepare(*load('week_19'),58,60)
        q = subset(p,reduce_ids(p,'frontier'))
        read, phase = phase_costs(q)
        for i in range(q.size):
            stats = phase_stats(compiler('frontier')(q,i))
            self.assertEqual(stats['rom_cx_equivalent'],read)
            self.assertEqual(stats['cx_equivalent'],phase[i])
        row, = measure('week_19',58,60,['frontier'],full=True)
        self.assertEqual((row['total_cx'],row['read_total'],row['selected']), (55572,18300,6420))

    def test_meter(self):
        scores = np.array([[4,3,2,1],[0,1,2,3]])
        gates = np.full((2,4),301)
        oracle = Meter(scores,gates)
        snap = search(oracle, 32, [8,16,32], np.random.default_rng(52))[-1]
        np.testing.assert_array_equal(oracle.total,302*snap.phases.sum(axis=1))

    def test_fixed_search(self):
        rows = measure('week_02',58,60,FIXED,full=True)
        self.assertEqual(len({r['selected'] for r in rows}),1)
        self.assertEqual(len({r['phases'] for r in rows}),1)


if __name__ == '__main__':
    unittest.main()
