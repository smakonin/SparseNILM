"""Integer budget, marginal cost, bucket counts and expected absolute loss."""
from collections import Counter
from fractions import Fraction
import math
import unittest
import numpy as np

from query_target9 import budget,eligible,growth,max_factor,max_price,totals
from verify_mark_counts9 import by_carry
from query_workloads9 import calculation,reads
from query_selection9 import selection,gain


class QueryPrice(unittest.TestCase):
    def test_classical_screen(self):
        rng=np.random.default_rng(7265)
        for n in (0,1,2,6,37,512,1061):
            for _ in range(15):
                a,b=rng.integers(0,1<<23,size=(2,n),dtype=np.int64)
                direct=0
                incumbent=None
                for x,y in zip(a,b,strict=True):
                    if incumbent is None or (x>>19)+(y>>19) <= (incumbent>>19):
                        direct+=1
                        if incumbent is None or x+y<incumbent:incumbent=x+y
                self.assertEqual(reads(a,b),direct)
                if n:self.assertEqual(incumbent,min(a+b))
        u=1<<19
        self.assertEqual(reads(np.array([0,u,0,2*u]),np.array([u,0,u,0])),3)

    def test_screen_price(self):
        # Two selected lists and one bypassed list with known target reads.
        h=Counter({(1024,'fresh','pairs'):2,(1024,'fresh','reads'):10,
                   (50,'fresh','pairs'):1,(50,'fresh','reads'):4})
        row=calculation('example','all',h,'fresh')
        self.assertEqual(row['calls21'],2)
        p=row['coarse_price_for_parity']
        self.assertAlmostEqual(2*673,10+2*1023*p)
        q=row['coarse_price_for_quarter']
        self.assertAlmostEqual((2*673+4+49*q)/(14+(2046+49)*q),.75)
        self.assertAlmostEqual(row['saving_at_half_coarse_price_pct'],
                               100*(1-(2*673+4+49/2)/(14+(2046+49)/2)))

    def test_least_searches(self):
        # Compare the sorted selection rule to every subset of seven calls.
        from itertools import combinations
        for values in ([0,1,512,1025,1733,2010,2720],[1190,1542,1542,1542,1542,1800,2600],
                       [0,1,100,400,512,500,512],[3,900,1024,1025,2048,2049,4096]):
            result=selection(Counter(values))
            improvements=[gain(n) for n in values if gain(n)>0]
            minima=[k for k in range(len(improvements)+1)
                    if any(sum(x)*4>=sum(values) for x in combinations(improvements,k))]
            self.assertEqual(bool(minima),bool(result['feasible']))
            if minima:
                self.assertEqual(min(minima),result['minimum_calls'])
                self.assertGreaterEqual(result['saved']*4,sum(values))
                self.assertLess(result['saved_one_less']*4,sum(values))
                self.assertGreaterEqual(result['saved_minimum']*4,sum(values))

    def test_first_qualifying_list(self):
        for n in range(2,898):
            self.assertLess(totals({n:1},441)[4],Fraction(1,4))
        self.assertEqual(budget(1024,441),672)
        self.assertEqual(totals({898:1},441)[4],Fraction(225,898))
        self.assertEqual(totals({1024:1},441)[4],Fraction(351,1024))
        self.assertLess(totals({1025:1},441)[4],Fraction(1,4))

    def test_exact_boundary(self):
        h=Counter({0:7,1:9,123:15,301:4,640:10,897:3,905:1})
        for setup in [0,4,31]:
            for t in [Fraction(1,10),Fraction(1,4),Fraction(2,5)]:
                f2,above=max_factor(h,t,setup=setup)
                self.assertGreaterEqual(totals(h,f2,setup=setup)[4],t)
                self.assertLess(totals(h,(f2+above)/2,setup=setup)[4],t)
                p=max_price(h,target=t,setup=setup)
                self.assertEqual(totals(h,441,p,setup)[4],t)
                self.assertLess(totals(h,441,p+Fraction(1,10000000),setup)[4],t)
        self.assertIsNone(max_price(h,setup=1000))
        self.assertFalse(eligible(673,441))
        self.assertTrue(eligible(674,441))

    def test_scale_and_cache_counts(self):
        h=Counter({0:8,1:17,3:50,4:99,5:20})
        self.assertEqual(growth(h,4),Counter({0:8,1:17,12:50,16:99,20:20}))
        for k in range(1,8):
            scaled=growth(h,k)
            self.assertEqual(sum(scaled.values()),sum(h.values()))
        with self.assertRaises(ValueError):growth(h,0)

    def test_carries(self):
        rng=np.random.default_rng(2112)
        for n in [3,4,11,32,135]:
            a,b=rng.integers(0,240,size=(2,n))
            ii=np.argsort(a+b,kind='stable')
            for u in [2,4,8,16,32,128,256,1024]:
                marks=by_carry(a[ii],b[ii],u)
                explicit=[sum((a[j]//u+b[j]//u<=(a[i]+b[i])//u) and i!=j for j in range(n)) for i in ii]
                np.testing.assert_array_equal(marks,explicit)


if __name__=='__main__':unittest.main()
