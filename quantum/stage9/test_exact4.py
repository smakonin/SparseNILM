"""Independent checks of the precision rule, rational rank law and work bound."""
from collections import defaultdict
from fractions import Fraction as Q
import math
import unittest

import numpy as np

from exact4 import METHODS, distribution, signature
from oracle9 import predicate, candidates, compress, validate
from encoding import load


def forward(a,b,levels,promote,budget):
    """Forward mass propagation by actual addresses, amplitudes and remaining work."""
    levels = list(levels)
    rank = np.argsort(a+b,kind='stable')
    pending = [defaultdict(Q) for _ in range(budget)]
    for i in range(4):
        pending[budget-1][i,0,True] = Q(1,4)
    end = [Q(0)]*4
    masks = {(i,f):predicate(a,b,21,f,i) for i in range(4) for f in levels}
    for t in reversed(range(budget)):
        for (i,level,reset),weight in pending[t].items():
            phase = masks[i,levels[level]]
            for k in range(1 if reset else 2):
                branch = weight if reset else weight/2
                if k+1>t:
                    end[i] += branch
                    continue
                amps = [Q(1,2)]*4
                if k:
                    signed = [-amp if sign else amp for sign,amp in zip(phase,amps)]
                    amps = [sum(signed)/2-amp for amp in signed]
                for j,amp in enumerate(amps):
                    if amp==0:
                        continue
                    improve = (a[j]+b[j],j)<(a[i]+b[i],i)
                    if improve:
                        next_state = j,level,True
                    elif promote and phase[j]:
                        next_state = i,level+1,True
                    else:
                        next_state = i,level,False
                    pending[t-k-1][next_state] += branch*amp**2
    return tuple(end[j] for j in rank)


class ExactFour(unittest.TestCase):
    def test_forward_address_enumeration(self):
        rng = np.random.default_rng(20261217)
        trials = list(rng.integers(0,1<<21,(4,2,4)))
        trials.append(np.array([[31,17,10,6],[9,23,30,34]]))
        trials.append(np.array([[0,0,0,0],[0,0,0,0]]))
        model = load('paper_02')[0]
        for x,y in ((39,42),(43,41)):
            a,b,_,_ = candidates(model,x,y)
            trials.append([compress(a,21),compress(b,21)])
        for a,b in trials:
            for levels,promote in METHODS.values():
                counts,_ = signature(a,b,levels)
                for budget in (1,2,3,9,32,40):
                    self.assertEqual(distribution(counts,budget,promote),
                                     forward(a,b,levels,promote,budget))

    def test_incumbent_at_optimum(self):
        # Uniform initial rank with no subsequent draw, and exactly one direct check.
        for levels,promote in METHODS.values():
            counts,_ = signature(np.arange(4),np.zeros(4,int),levels)
            self.assertEqual(distribution(counts,1,promote),(Q(1,4),)*4)
            self.assertEqual(distribution(counts,2,promote),
                             tuple(Q(n,16) for n in (7,5,3,1)))

    def test_real_oracles_across_all_levels(self):
        model = load('paper_02')[0]
        for x,y in ((39,42),(43,41)):
            a,b,_,_ = candidates(model,x,y)
            a,b = compress(a,21),compress(b,21)
            for i in range(4):
                prior = np.ones(4,bool)
                for f in METHODS['adaptive2'][0]:
                    mask,_,_ = validate(a,b,21,f,i)
                    self.assertFalse((mask&~prior).any())
                    self.assertTrue(((a+b)[mask]-(a[i]+b[i])<=2*(1<<(21-f))-2).all())
                    prior = mask

    def test_geometric_round_bound(self):
        # An exhaustive finite check of the inequalities in the proof, not its basis.
        for q in range(1,10):
            d = 1<<q
            k = np.arange(1,math.ceil(math.sqrt(d))+1)
            for m in range(1,d):
                theta = math.asin(math.sqrt(m/d))
                exact = np.cumsum(np.sin((2*k-1)*theta)**2)/k
                theory = .5-np.sin(4*k*theta)/(4*k*math.sin(2*theta))
                np.testing.assert_allclose(exact,theory,atol=2e-13)
                threshold = 1 if 2*m>d else 1/math.sin(2*theta)
                self.assertLessEqual(threshold,math.sqrt(d/m)+1e-12)
                self.assertTrue((exact[k>=threshold-1e-12]>=.25-1e-12).all())

    def test_input_validation(self):
        with self.assertRaises(ValueError):
            signature(np.arange(5),np.arange(5),(2,21))
        with self.assertRaises(ValueError):
            distribution(((2,1,2,3),),4)
        with self.assertRaises(ValueError):
            distribution((),0)


if __name__=='__main__':
    unittest.main()
