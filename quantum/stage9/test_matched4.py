"""Independent address-level checks of matched4.py, including costs at the optimum."""
from fractions import Fraction as Q
from functools import cache
import unittest

import numpy as np

from matched4 import POLICIES, exact_work, signature
from oracle9 import predicate


def reference(a,b,levels,response,budget):
    """Enumerate actual measurement probabilities using signed amplitudes."""
    order=np.argsort(a+b,kind='stable').tolist()
    rank=[order.index(i) for i in range(4)]
    width=4+4*len(levels)+1
    masks={(i,l):predicate(a,b,21,f,i) for i in range(4) for l,f in enumerate(levels)}
    @cache
    def rec(i,level,reset,t):
        y=[Q(0)]*width
        powers=(0,) if reset else (0,1)
        for k in powers:
            branch=Q(1,len(powers))
            if k+1>t:
                y[rank[i]]+=branch
                continue
            m=masks[i,level]
            amps=[Q(1,2)]*4
            if k:
                y[4+4*level+rank[i]]+=branch
                signed=[-v if s else v for v,s in zip(amps,m)]
                amps=[sum(signed)/2-v for v in signed]
            for j,amp in enumerate(amps):
                if not amp:
                    continue
                weight=branch*amp**2
                y[-1]+=weight*int(j!=i)
                if rank[j]<rank[i]:
                    state=(j,level,True)
                elif m[j] and response!='hold':
                    state=(i,level+int(response=='raise'),True)
                else:
                    state=(i,level,False)
                for n,v in enumerate(rec(*state,t-1-k)):
                    y[n]+=weight*v
        return y
    out=[sum(z)/4 for z in zip(*(rec(i,0,True,budget-1) for i in range(4)))]
    out[-1]+=1
    return out


class Matched(unittest.TestCase):
    def test_stopped_measurements_and_costs(self):
        # Vary the address order, include integer ties and a spurious mark
        # at the optimum. Check both possible powers at the stopping point.
        lists=[([0,0,0,0],[0,0,0,0]),([901734,8,0,1938810],[0,1,2,0]),
               ([0,5,10,2],[6,3,2,3])]
        for a,b in lists:
            a,b=np.array(a),np.array(b)
            for name in ('fixed21','hold2','hold2reset','jump2','adaptive2'):
                levels,response=POLICIES[name]
                counts,_=signature(a,b,levels)
                for budget,(den,r,ph,reads) in enumerate(exact_work(counts,response,11),1):
                    if budget in (1,2,3,4,9,10,11):
                        self.assertEqual([Q(k,den) for k in (*r,*ph,reads)],
                                         reference(a,b,levels,response,budget))
    def test_initialization_and_after_hit(self):
        law=list(exact_work(((0,1,2,3),),'raise',40))
        den,ranks,phase,reads=law[0]
        self.assertEqual((sum(ranks),sum(phase),reads),(den,0,den))
        self.assertGreater(law[-1][2][0],0)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            list(exact_work(((1,1,2,3),),'raise',20))
        with self.assertRaises(ValueError):
            list(exact_work(((0,0,2,3),),'hold',20))
        with self.assertRaises(ValueError):
            list(exact_work(((0,1,2,3),),'reset',0))
