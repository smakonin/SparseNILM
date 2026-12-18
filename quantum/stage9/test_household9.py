"""Checks for the second household and chronological sensitivity analysis."""
import unittest

import numpy as np

from r1hz_minutes import reduce_minutes, keep_marker, START, TRAIN, TEST, ORDER
from replicate9 import omit


class Household(unittest.TestCase):
    def test_absolute_times_and_channels(self):
        self.assertEqual(START+TRAIN*60,1509778800)
        self.assertEqual(START+(TRAIN+TEST)*60,1510383600)
        self.assertEqual(len(set(ORDER)),18)
        self.assertNotIn('MAIN',ORDER)
        self.assertEqual(ORDER.count('DRYR'),1)

    def data(self,n=120):
        x=np.ones((n,21),float)
        x[:,0]=np.arange(START,START+n)
        x[:,2:]=0
        return x

    def test_half_up_and_omitted_seconds(self):
        x=self.data()
        x[:30,2]=.1
        x[60:62,1]=0
        x[60:62,2:]=np.nan
        x[62:91,12]=.1
        d,sec=reduce_minutes(x,START)
        np.testing.assert_array_equal(sec,[60,58])
        self.assertEqual((d[0,0],d[1,10]),(1,1))
        self.assertEqual(d.sum(),2)
        self.assertEqual([keep_marker(s) for s in ('','t','+','s')],[1,1,0,0])
        with self.assertRaises(ValueError):
            keep_marker('unknown')

    def test_reject_gaps_and_bad_measurements(self):
        x=self.data()
        x[70,0]-=1
        with self.assertRaises(ValueError):
            reduce_minutes(x,START)
        x=self.data()
        x[:6,1]=0
        with self.assertRaises(ValueError):
            reduce_minutes(x,START)
        for y in (np.nan,.12,-1.,200.):
            x=self.data()
            x[8,4]=y
            with self.assertRaises(ValueError):
                reduce_minutes(x,START)

    def test_window_omits_both_ends(self):
        q=np.arange(66).reshape(11,6)
        for span in (1,2,5,10):
            windows=omit(q,span)
            self.assertEqual(len(windows),len(q)+1-span)
            for i,total in enumerate(windows):
                removed=set(range(i,i+span))
                keep=[k for k in range(len(q)) if not removed.intersection((k-1,k))]
                np.testing.assert_array_equal(total,q[keep].sum(axis=0))
        with self.assertRaises(ValueError):
            omit(q,11)


if __name__=='__main__':
    unittest.main()
