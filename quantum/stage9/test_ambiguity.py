"""Independent checks of search eligibility and the uncapped conflict law."""
from fractions import Fraction as F
from itertools import product
import unittest
import numpy as np
from ambiguity9 import probabilities,counts,gap_diagnostic
from scaling9 import ceiling,projection
from oracle9 import predicate

def enumerate_first(a,b,f):
    order=sorted(range(len(a)),key=lambda k:(a[k]+b[k],k))
    paths={}
    for i in order:
        hits=np.flatnonzero(predicate(a,b,21,f,i))
        if i==order[0]:
            paths[i]=F(1)
            after=bool(len(hits))
        else:
            # Every marked hit is equally likely. A hit on a worse key ends this path.
            paths[i]=sum((paths.get(j,F(0)) for j in hits),F(0))/len(hits)
    q=sum(paths.values())/len(order)
    return 1-q,q if after else F(0)

class Ambiguity(unittest.TestCase):
    def test_gap_diagnostic(self):
        marks=np.array([0,1,2,1,0,1,2],dtype=np.uint8)
        outside=np.array([1,1,0,1,0,0,0],dtype=bool)
        eligible=np.array([1,0,1,1,0,1,0],dtype=bool)
        self.assertEqual(gap_diagnostic(marks,outside,eligible),
                         dict(outside=3,before_outside=2,eligible=4,
                              eligible_before=2,eligible_after=1,
                              eligible_outside=2,eligible_before_outside=1))
        with self.assertRaises(ValueError):
            gap_diagnostic(marks,outside[1:],eligible)
        outside[2]=True
        with self.assertRaises(ArithmeticError):
            gap_diagnostic(marks,outside,eligible)

    def test_isolated_best_and_close_losers(self):
        # u=4. Rank zero has a gap of 8, but rank one can mark rank two.
        a,b=np.array([0,8,9]),np.zeros(3,dtype=np.int64)
        m,_,_=counts(a,b,2)
        np.testing.assert_array_equal(m,[0,2,2])
        before,after=probabilities(m)
        self.assertAlmostEqual(before,1/4)
        self.assertEqual(after,0.)

    def test_fallback_and_padding(self):
        self.assertEqual([ceiling(n) for n in [0,1,454,455,512,513,641,642,2434]],
                         [0,1,454,454,454,641,641,641,1281])
        for n in range(2,10001):
            self.assertEqual(ceiling(n)<n,(455<=n<=512 or n>=642))

    def test_setup_and_price(self):
        t={4:3,1024:5,2434:2}
        self.assertEqual(projection(t,1)['eligible'],7)
        self.assertEqual(projection(t,2)['eligible'],0)
        self.assertEqual(projection(t,1,1)['charged'],projection(t,1)['scan'])
        self.assertEqual(projection(t,1)['charged'],12+5*641+2*1281)
        with self.assertRaises(ValueError):projection(t,0)

    def test_extremes(self):
        for n in range(2,48):
            self.assertEqual(probabilities(np.arange(n)),(0.,0.))
            a,b=probabilities(np.full(n,n-1))
            self.assertAlmostEqual(1-a,(1+1/(n-1))**(n-1)/n)
            self.assertAlmostEqual(b,1-a)

    def test_all_three_word_lists(self):
        for row in product(range(4),repeat=6):
            a,b=np.array(row[:3]),np.array(row[3:])
            m,lower,upper=counts(a,b,1)
            u,v=probabilities(m)
            self.assertLessEqual(probabilities(lower)[0],u+1e-14)
            self.assertLessEqual(u,probabilities(upper)[0]+1e-14)
            ref=enumerate_first(a,b,20)
            self.assertAlmostEqual(u,float(ref[0]))
            self.assertAlmostEqual(v,float(ref[1]))

    def test_irregular_sizes(self):
        rng=np.random.default_rng(20261217)
        for n in (2,3,4,5,6,7,8,11,15,16,19,31,32,37,67):
            for f in (2,4,8,12,20):
                a,b=rng.integers(0,1<<21,(2,n),dtype=np.int64)
                m,_,_=counts(a,b,21-f)
                order=np.argsort(a+b,kind='stable')
                np.testing.assert_array_equal(m,[predicate(a,b,21,f,i).sum() for i in order])
                for p,q in zip(probabilities(m),enumerate_first(a,b,f)):
                    self.assertAlmostEqual(p,float(q))

    def test_fixed_total_is_not_sufficient(self):
        # Hold the number of addresses fixed while varying the score gaps.
        v=np.arange(16,dtype=np.int64)
        clear=counts(v<<20,v*0,19)[0]
        close=counts(v,v*0,19)[0]
        self.assertEqual(probabilities(clear),(0.,0.))
        self.assertGreater(probabilities(close)[0],.8)
        # Now change just the split of a sum between its operands.
        a,b=np.array([0,0,0]),np.array([2,4,7])
        c,d=np.array([0,1,0]),np.array([2,3,7])
        np.testing.assert_array_equal(a+b,c+d)
        self.assertNotEqual(counts(a,b,2)[0][0],counts(c,d,2)[0][0])
