"""No network calls or package imports beyond NumPy are needed for the controller tests."""
import importlib.util
import unittest
import numpy as np
from feedback9 import example,decision,prediction,plan,ARMS

class Feedback(unittest.TestCase):
    def test_all_reachable_updates(self):
        self.assertEqual(sorted(plan()),sorted((i,a) for i in (0,1) for a in ARMS))
        for index,arm in plan():
            inst=example(index)
            probs=[]
            for h in range(16):
                first,second=h%4,h//4
                tag,p=prediction(inst,arm,h)
                win=inst.win in (first,second)
                conflict=((first==inst.loss or (first!=inst.win and second==inst.loss)) and arm!='hold2')
                self.assertEqual(tag,int(win)+2*int(conflict))
                i,f,k,t=decision(inst,arm,h)
                self.assertEqual((i,f,t),(inst.win if win else inst.old,4 if conflict else 2,tag))
                self.assertEqual(int(p.sum()),1)
                sharp=(arm=='point' or (arm=='adaptive' and first==inst.loss and second!=inst.win))
                self.assertEqual(p[inst.win],1 if sharp else .25)
                probs.append(p[inst.win])
            self.assertEqual(np.mean(probs),dict(uniform=.25,point=1.,adaptive=.390625,hold2=.25)[arm])

    def test_conflict_then_better(self):
        for index in range(2):
            inst=example(index)
            h=inst.loss+4*inst.win
            self.assertEqual(decision(inst,'adaptive',h),(inst.win,4,0,3))
            self.assertEqual(decision(inst,'hold2',h),(inst.win,2,0,1))

    def test_unsupported(self):
        for arm,h in [('unknown',0),('hold2',-1),('adaptive',16)]:
            with self.assertRaises(ValueError):decision(example(0),arm,h)

    @unittest.skipUnless(all(importlib.util.find_spec(n) for n in ('qiskit','qiskit_aer','qiskit_ibm_runtime')),
                         'Circuit replay requires the optional Qiskit environment')
    def test_compiled_truth_tables(self):
        import feedback9 as direct
        import feedback_compact as compact
        for i,a in plan():
            for module in (direct,compact):
                qc=module.trial(i,a)
                module.check_ideal(qc,i,a)
                expected=16 if module is direct else (4 if a=='adaptive' else 2)
                self.assertEqual(qc.count_ops().get('if_else'),expected)

if __name__=='__main__':unittest.main()
