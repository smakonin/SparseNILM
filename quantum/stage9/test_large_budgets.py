"""Tests of list selection and shared budget comparisons without a compiler."""
from fractions import Fraction
import math
import unittest
import numpy as np

from large_robustness9 import all_budgets,frontier
from large_tables9 import eligibility,factor_index,first_pass,grid_results


class BudgetSelection(unittest.TestCase):
    def test_all_attainable(self):
        endpoints,ix=all_budgets([512,1024])
        self.assertEqual(len(endpoints),4317)
        self.assertEqual((endpoints[0],endpoints[-1]),(1,6400))
        at=endpoints.index(Fraction(400))
        self.assertEqual((ix[512][at]+1,ix[1024][at]+1),(453,640))
        for d in [512,1024]:
            # Independently check both sides of every interval with rational arithmetic.
            for j,x in enumerate(endpoints):
                b=int(ix[d][j])+1
                self.assertLess((b-1)**2,x*d)
                self.assertLessEqual(x*d,b*b)
                if j:
                    mid=(x+endpoints[j-1])/2
                    self.assertLess((b-1)**2,mid*d)
                    self.assertLessEqual(mid*d,b*b)

    def test_hundredths(self):
        for d in [512,1024,2048,4096]:
            for i in range(100,8001):
                u=factor_index(i,d)
                self.assertLess((100*u)**2,i*i*d)
                self.assertLessEqual(i*i*d,(100*(u+1))**2)
            for f in range(1,81):
                self.assertEqual(factor_index(100*f,d)+1,math.ceil(f*math.sqrt(d)))

    def test_strict_screen(self):
        hist={512:np.bincount([454,455,455,512],minlength=513),
              1024:np.bincount([641,642,674],minlength=1025)}
        a=eligibility(hist,2000)
        b=eligibility(hist,2100)
        self.assertEqual((a['still_eligible'],b['still_eligible']),(5,2))
        self.assertEqual(a['allowance'],4*454+3*641)
        self.assertEqual(b['rechecked'],454+2*455+477+641+642+673)

    def test_both_ceilings(self):
        # First budget has enough address accuracy, second enough destination accuracy.
        # The last point fails again. The search cannot assume monotonic state errors.
        x=np.array([[4,6,4,3],[3,2,2,3]])
        self.assertEqual(first_pass(x,[5,2]),2)
        self.assertIsNone(first_pass(x,[3,2]))
        ref=np.array([[9,5,4,3],[5,2,1,1],[1,2,3,4],[1,2,3,4],
                      [20,40,60,80],[1,2,3,4],[0,0,0,0],[1,1,1,1]],dtype=float)
        val=ref.copy()
        val[:2]=x
        rows=grid_results({512:np.bincount([480],minlength=513)},1,
                          {'fixed21':ref,'other':val},2,1)
        self.assertEqual([r['factor'] for r in rows],[2,3])
        self.assertEqual(rows[1]['saved_pct'],-50)

    def test_first_price_crossing(self):
        rows=[dict(policy=name,cx=c,reads=r,feasible=int(ok)) for name,c,r,ok in
              [('fixed21',120,8,True),('two',100,10,True),('four',110,9.5,True),
               ('other',105,8,False)]]
        result=frontier('fixture','integer',rows)
        self.assertEqual(result['alternative'],'four')
        self.assertEqual(result['first_crossover'],'fixed21')
        self.assertEqual(result['cx_per_read'],10)


if __name__=='__main__':unittest.main()
