"""Small direct tests for the optional C++17 numerical extension."""
from pathlib import Path
import os
import shutil
import tempfile
import unittest

import numpy as np
from large_inputs9 import POLICIES, encode_batch
from large_law9 import FIELDS,compile_law,library,costs,transform
from verify_large9 import direct,real_law


@unittest.skipUnless(shutil.which(os.environ.get('CXX','c++')), 'C++17 compiler required for the numerical extension')
class Law(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder=tempfile.TemporaryDirectory()
        cls.runlaw=library(compile_law(Path(cls.folder.name)/'transfer.so'))

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_individual_draws(self):
        # Padded and unpadded, optimum at 0 and away from 0, shared
        # destinations, equal keys, spurious marks, and an oversized last draw.
        cases=[
            ([1,0],[0,1],[8,9]),
            ([0,8,9],[0,0,0],[1,4,1]),
            ([1000002,1000001,999999],[1,2,4],[4,2,3]),
            ([1,3,9,3],[5,0,1,0],[4,2,1,2]),
            ([1000000,0,9,4,1],[0,3,2,2,1],[7,9,8,8,9]),
            ([99,140001,313131,11343,201,6023,85],[1,2,0,5,3,4,5],[0,0,1,2,1,3,3]),
            ([i*i+100 for i in range(9)],[87-3*i for i in range(9)],[i%3 for i in range(9)])]
        bs=list(range(1,16))
        for i,(a,b,dst) in enumerate(cases):
            a,b,dst=map(np.asarray,(a,b,dst))
            d=1<<(len(a)-1).bit_length()
            data=encode_batch([(a,b,dst,1)],d)
            for policy in ['fixed21','hold2','hold2reset','jump2','adaptive4','adaptive2']:
                reference=direct(a,b,dst,policy,max(bs))
                model=costs(self.runlaw,data,policy,bs,period=256,bits=52)
                positive=real_law(data[0],policy,bs)
                for field in FIELDS:
                    np.testing.assert_allclose(positive[field],reference[field],rtol=1e-12,atol=1e-12,
                                               err_msg=str(('positive',i,policy,field)))
                    np.testing.assert_allclose(model[field],reference[field],rtol=5e-12,
                                               atol=5e-10 if field=='cx' else 1e-12,
                                               err_msg=str(('transform',i,policy,field)))

    def test_weighted_runs_and_period(self):
        rng=np.random.default_rng(2318)
        items=[(rng.integers(0,2**22,n),rng.integers(0,2**23,n),rng.integers(3,9,n),n-14)
               for n in [17,19,31,32]]
        data=encode_batch(items,32)
        budgets=[1,2,4,12,50,79,112,145]
        for key in POLICIES:
            want=[real_law(row,key,budgets) for row in data]
            got=costs(self.runlaw,data,key,budgets,period=2048,bits=51,jobs=2)
            for k in FIELDS:
                np.testing.assert_allclose(got[k],sum(i[k] for i in want),rtol=2e-10,
                      atol=5e-7 if k=='cx' else 2e-10,err_msg=str((key,k)))

    def test_signed_terminal_loss(self):
        # Include a nontrivial padding fallback, repeated destinations, ties,
        # positive and negative changes in the absolute error.
        for n in [3,5]:
            a=np.array([15,5,3,2,17][:n])
            b=np.array([2,1,3,2,12][:n])
            ids=np.arange(n)
            order=np.argsort(a+b,kind='stable')
            best=int(order[0])
            d=1<<(n-1).bit_length()
            panel=encode_batch([(a,b,ids,1)],d)
            target=np.array([-32,18,50,0,-6][:n])
            target[best]=0
            panel[0,3,:n]=target[order]
            panel[0,3,n]=target[0]
            budgets=np.arange(1,15)
            got=costs(self.runlaw,panel,'adaptive2',budgets,period=512,bits=48)['joint']
            ref=sum(v*direct(a,b,ids==i,'adaptive2',14)['joint']
                    for i,v in enumerate(target) if v)
            np.testing.assert_allclose(got,ref,rtol=1e-10,atol=2e-12)

    def test_size_and_mass(self):
        data=encode_batch([(np.arange(6),np.arange(6),np.arange(6),1)],8)
        for z in [[1],[-1],[],[1.5j]]:
            with self.assertRaises(ValueError):
                transform(self.runlaw,data,'adaptive2',z)
        with self.assertRaises(ValueError):
            costs(self.runlaw,data,'adaptive2',[0])
        z=np.array([.2,.9,.99j,-.7+.5j])
        for policy in POLICIES:
            result=transform(self.runlaw,data,policy,z)
            np.testing.assert_allclose(result[:,-1],1,rtol=1e-12,atol=2e-14)
