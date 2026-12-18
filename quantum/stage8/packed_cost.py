"""Vectorized exact count of Stage 4 packed unary reads at incumbent zero."""
import numpy as np

from codec8 import encoded, make_layout
from run import phase_stats,verify_score
from gates import execute
from verify import operands


def costs(a,b):
    """One row per precision, one column per live candidate. Return CX and qubits."""
    if a.shape!=b.shape or a.ndim!=2 or not a.shape[1]:
        raise ValueError('Expected matching nonempty matrices')
    m,n = a.shape
    q = (n-1).bit_length()
    if a.min()<0 or b.min()<0 or max(a.max(),b.max())>=1<<31:
        raise ValueError('Packed counter expects nonnegative factors under 2^31')
    # Fixed visual spacing does not affect the popcount or common bits.
    both = np.zeros((m,1<<q),np.int64)
    both[:,:n] = a | (b<<31) | (1<<62)
    either = both
    read = np.zeros(m,dtype=np.int64)
    while both.shape[1]>1:
        common = both[:,::2] & both[:,1::2]
        low,high = either[:,::2],either[:,1::2]
        either = low|high
        # Every bit emitted at a child that was not inherited from its parent.
        read += np.bitwise_count(both[:,::2]^both[:,1::2]).sum(axis=1,dtype=np.int64)
        if common.shape[1]>1:
            read += 12*(either!=common).sum(axis=1)
            read += 2*((low!=common)&(high!=common)).sum(axis=1)
        both = common
    widths = np.frexp(a.max(axis=1)+b.max(axis=1))[1].astype(np.int64).clip(min=1)
    first = a[:,0]+b[:,0]
    low = np.frexp(first & -first)[1]-1
    comparator = np.where(first,3+12*(widths-low-1),0)
    return 2*read,2*read+32*widths+comparator,2*q+3*widths+1


def check(a,b,f,layout='packed',expected=None):
    p = encoded(a,b,f)
    make = make_layout(layout)
    operands(p,verify_score(p,make)[0])
    circuit = make(p,0)
    operands(p,circuit)
    np.testing.assert_array_equal(execute(circuit),p.better_mask(0))
    s = phase_stats(circuit)
    observed = s['rom_cx_equivalent'],s['cx_equivalent'],s['qubits']
    if expected is not None and tuple(expected)!=observed:
        raise ArithmeticError((observed,expected))
    return observed
