"""Check classical kernels independently on empty, singleton and tied lists."""
from collections import Counter
from itertools import pairwise
from pathlib import Path
import random
import shutil
import os
import tempfile
import unittest

import numpy as np
from classical_screen9 import SEQUENCE,compiler,prepare,run_one


class TestClassicalControl(unittest.TestCase):
    def test_schedule(self):
        self.assertTrue(all(sorted(row)==list(range(4)) for row in SEQUENCE))
        self.assertTrue(all(sorted(col)==list(range(4)) for col in zip(*SEQUENCE,strict=True)))
        self.assertEqual(Counter(p for row in SEQUENCE for p in pairwise(row)),
                         Counter((i,j) for i in range(4) for j in range(4) if i!=j))

    def test_checks(self):
        for a,b in [([-1],[2]),([1<<32],[1]),([1<<31],[1<<31]),([2],[1,4])]:
            with self.assertRaises((ArithmeticError,ValueError)):
                prepare([(np.array(a),np.array(b))],[0])

    @unittest.skipUnless(shutil.which(os.environ.get('CXX','c++')),'Needs C++17')
    def test_methods(self):
        u=1<<19
        sample=[([],[]),([2],[5]),([u-1,0,u],[u-1,u,0]),([1,3],[7,5]),
                ([1<<31,(1<<31)-1],[(1<<31)-1,(1<<31)-1])]
        arrays,sequence,refs=prepare([(np.array(x,np.int64),np.array(y,np.int64))
                                      for x,y in sample],[0,1,0,2,3,4,2,2])
        self.assertEqual(refs.tolist(),[(1<<32)-1,0,1,0,1])
        with tempfile.TemporaryDirectory() as root:
            run,_=compiler(Path(root))
            rows=run_one(run,arrays,sequence,refs,2,random.Random(17))
            self.assertEqual(len(rows),32)
            self.assertEqual(Counter(r['position'] for r in rows),{i:8 for i in range(1,5)})


if __name__=='__main__':
    unittest.main()
