"""Small exact tests for the additional stored-sum control."""
import unittest

import numpy as np

from precomputed9 import WIDTHS, STATIC, encode, phase, ladder_cx, execute


class StoredScore(unittest.TestCase):
    def test_address_and_cost(self):
        # Tied full scores, an exact threshold on a power of two, and padding.
        for vals in ([7, 0, 7, 2, 7], [0]*8, [1 << 20, 1 << 21, (1 << 21)-1, (1 << 21)-2]):
            s = np.array(vals, np.int64)
            d = 1 << (len(s)-1).bit_length()
            table = encode([(s, np.arange(len(vals)), 1)], d)[0]
            order = sorted(range(len(vals)), key=lambda i: (vals[i], i))
            for i, f in enumerate(WIDTHS):
                u = 1 << (21-f)
                for old in range(d):
                    r = order.index(old) if old < len(vals) else len(vals)
                    c = phase(s, f, old)
                    mask = execute(c)
                    expected = [old >= len(vals) or ((v, j) < (vals[old], old) if f == 21
                                else (j != old and v//u <= vals[old]//u)) for j, v in enumerate(vals)]
                    np.testing.assert_array_equal(mask, expected + [False]*(d-len(vals)))
                    self.assertEqual(table[STATIC+2*i, r], sum(expected))
                    self.assertEqual(table[STATIC+2*i+1, r],
                                     c.stats()['cx_equivalent'] + ladder_cx(d.bit_length()-1))

    def test_sum_before_truncation(self):
        # Incumbent 2, challenger (1,3). At a step of 4 the separated
        # floors mark the challenger. The floor of the sum excludes it.
        self.assertTrue(1//4 + 3//4 <= 2//4)
        self.assertFalse(execute(phase([2, 4], 19, 0))[1])
        self.assertTrue(execute(phase([2, 4], 19, 1))[0])

    def test_invalid_call(self):
        for args in [([], 2, 0), ([2, 1], 22, 0), ([2, 1], 3, 2)]:
            with self.assertRaises(ValueError):
                phase(*args)


if __name__ == '__main__':
    unittest.main()
