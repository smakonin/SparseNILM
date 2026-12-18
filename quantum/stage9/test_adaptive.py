"""Invariant, gate cost, sampling, resource and traceback tests."""
from itertools import product
import unittest
import numpy as np

from oracle9 import (SEED, PRIMARY, Decoder, candidates, cap, compress, predicate,
                     statevector, stream, validate)
from controller import Bank,simulate
from trials9 import arrays
from encoding import load
from trellis import exact
from paths9 import propagate,empty
from packed_cost import costs


def one(a,b,target,levels):
    d = 1<<(len(a)-1).bit_length()
    return Bank(*arrays([(a,b)],d),target,levels)


class OracleTests(unittest.TestCase):
    def test_lower_bound(self):
        for a,b,c,d in product(range(8),repeat=4):
            x,y = np.array([a,c]),np.array([b,d])
            for old in range(2):
                actual = predicate(x,y,3,3,old)
                coarse = predicate(x,y,3,1,old)
                self.assertFalse(coarse[old])
                self.assertFalse((actual&~coarse).any())

    def check_rows(self,a,b,target,levels):
        bank = one(a,b,target,levels)
        for f,lev in bank.levels.items():
            for old in range(bank.d):
                mask,s,c = validate(a,b,target,f,old)
                self.assertEqual(s['cx_equivalent'],bank.price(f,0,old))
                self.assertEqual(s['rom_cx_equivalent'],lev.read[0])
                self.assertEqual(s['qubits'],2*bank.q+1+3*lev.widths[0])
                self.assertEqual(mask.sum(),lev.count[0,old])
                self.assertFalse(mask[old])

    def test_zero_and_overflowing_threshold(self):
        for n in (2,3,4,7):
            a = np.zeros(n,np.int64)
            self.check_rows(a,a,4,(0,1))
            self.check_rows(a+7,a+7,4,(1,2))

    def test_mixed_widths(self):
        a = np.array([2**31+5,3,9,2**31],np.int64)
        self.check_rows(a,np.arange(4),24,(2,4,8,12))

    def test_random_incumbents(self):
        rng = np.random.default_rng(SEED)
        for n in (2,3,4,5,7,8,9,15,17):
            a,b = rng.integers(0,1<<22,(2,n))
            self.check_rows(a,b,21,PRIMARY)

    def test_real_false_positive(self):
        a,b,d,_ = candidates(load('paper_02')[0],39,42)
        a,b = compress(a,21),compress(b,21)
        self.assertEqual((a+b).argmin(),3)
        self.assertEqual(np.flatnonzero(predicate(a,b,21,2,3)).tolist(),[0])
        self.assertFalse(predicate(a,b,21,4,3).any())
        self.assertNotEqual(d[0],d[3])

    def test_packed_control(self):
        rng = np.random.default_rng(SEED)
        a,b = rng.integers(0,4096,(2,5,16))
        n = np.array([9,11,14,15,16])
        bank = Bank(a,b,n,18,(2,7))
        for row,length in enumerate(n):
            exp = costs(a[row:row+1,:length],b[row:row+1,:length])
            self.assertEqual(bank.price(18,row,0),exp[1][0])


class SearchTests(unittest.TestCase):
    def test_conditional_sampler(self):
        a = np.array([3,7,0,12,6])
        b = np.array([4,0,5,2,3])
        bank = one(a,b,4,(1,2))
        for f in bank.levels:
            for old in range(bank.d):
                mask = predicate(a,b,4,f,old)
                for marked in (True,False):
                    ids = np.flatnonzero(mask==marked)
                    if not len(ids):
                        continue
                    v = (np.arange(len(ids))+.5)/len(ids)
                    u = np.full(len(ids),0. if marked else np.nextafter(1.,0.))
                    samples = bank.sample(f,np.zeros(len(ids),int),np.full(len(ids),old),
                                          np.zeros(len(ids),int),u,v)
                    np.testing.assert_array_equal(np.sort(samples),ids)

    def test_budget(self):
        x,y = np.random.default_rng(SEED).integers(0,30000,(2,29))
        bank = one(x,y,14,PRIMARY)
        for k in (1,4,16,20):
            res = simulate(bank,(*PRIMARY,14),[0]*256,SEED,k)
            self.assertTrue(np.all(res['phases']+res['checks']<=cap(29,k)+res['fallback']))
            self.assertTrue(np.all(res['chosen']<29))
            self.assertTrue(np.all(res['fine_reads']<=res['checks']))
            self.assertTrue(np.all(res['read_cx']+res['diffusion_cx']<=res['cx']))
            np.testing.assert_array_equal(res['phases'],sum(res['phases_'+str(f)]
                                            for f in (*PRIMARY,14)))

    def test_adaptation_and_ablation(self):
        a,b = np.array([4,2,7,1]),np.array([3,2,1,5])
        bank = one(a,b,8,(1,3))
        res = simulate(bank,(1,3,8),[0]*1024,SEED,20)
        held = simulate(bank,(1,3,8),[0]*1024,SEED,20,escalate=False)
        self.assertTrue((res['raises']>0).all())
        self.assertFalse(held['raises'].any())
        self.assertLess((res['chosen']!=1).sum(),(held['chosen']!=1).sum())

    def test_tied_order(self):
        a = np.array([1,2,3,4])
        bank = one(a,4-a,8,(1,4))
        result = simulate(bank,(1,4,8),[0]*128,SEED,32)
        self.assertTrue((result['chosen']==0).all())

    def test_bad_schedules(self):
        a = np.arange(4)
        bank = one(a,a,12,(4,8))
        for bad in [(8,4,12),(4,8),(4,4,12)]:
            with self.assertRaises(ValueError):
                simulate(bank,bad,[0],SEED)

    def test_reference_propagation(self):
        d = Decoder('week_05')
        data = stream('week_05')
        windows = [d.build(data[i:i+8]) for i in range(0,56,7)]
        for hybrid in (True,False):
            stats = empty()
            paths = propagate(windows,(*PRIMARY,24),[SEED,11],hybrid,stats)
            self.assertEqual(paths,[exact(w)[0] for w in windows])
            self.assertGreater(stats['cpu_words'],0)

    def test_real_gate_trajectory(self):
        from gates9 import GateBank,SCHEDULE
        a,b,_,_ = candidates(load('paper_02')[0],58,60)
        a,b = compress(a,21),compress(b,21)
        bank = GateBank(a,b,SCHEDULE)
        res = simulate(bank,SCHEDULE,[0],SEED)
        self.assertEqual(res['chosen'][0],(a+b).argmin())
        self.assertEqual(sum(r['phase_cx'] for r in bank.log)+res['diffusion_cx'][0],res['cx'][0])


if __name__=='__main__':
    unittest.main()
