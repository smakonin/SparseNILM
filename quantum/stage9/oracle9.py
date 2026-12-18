"""A reversible lower-bound challenger oracle with a measured incumbent."""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'stage8'))
from codec8 import CASES, BITS, Decoder, candidates, compress, encoded, make_layout, save, stream
from gates import execute, mark_less
from run import phase_stats, verify_score, export
from verify import operands
from boundary import cap, SEED
from qsv import marked_probability, statevector

PRIMARY = (4,8,12)
FIRST = (2,4,8,12)
FIXED = make_layout('packed')


def ladder_cx(q):
    return 1+12*(q-2) if q>=2 else 0


def exclude(c,addr,old,tmp):
    """Invert just the indicated address, leaving the ladder workspace clean."""
    start = len(c.ops)
    for k,wire in enumerate(addr):
        if not ((old>>k)&1):
            c.gate('x',wire)
    current = addr[0]
    for wire,t in zip(addr[1:-1],tmp):
        c.gate('ccx',current,wire,t)
        current = t
    stop = len(c.ops)
    if len(addr)==1:
        c.gate('z',current)
    else:
        c.gate('cz',current,addr[-1])
    c.undo(start,stop)


def challenger(p,old,limit):
    """Mark valid coarse sums <= limit, except old. Invalid old marks all live."""
    if len(p.source)<2 or not p.present[p.source].all() or p.spec.guard:
        raise ValueError('Use at least two supported contiguous log entries')
    c = FIXED(p,old)
    if old>=len(p.source):
        return c
    if limit<p.at(old)[0]:
        raise ValueError('The incumbent must be in its own bound')
    # Replace only the threshold section. Both packed reads and the ripple
    # adder are unchanged, including their exact inverse.
    end = c.sections['uncompute']
    del c.ops[end:]
    addr = c.registers['address']
    tmp = c.registers['scratch']
    valid = c.registers['valid'][0]
    if limit+1 >= (1<<p.work_bits):
        c.gate('z',valid)
    else:
        mark_less(c,c.registers['right'],limit+1,valid,tmp)
    exclude(c,addr,old,tmp)
    c.sections['compare_or_copy'] = len(c.ops)-end
    c.undo(0,end)
    return c


def make_phase(a,b,target,f,old):
    """a and b already have target precision. Only the measured score sets the limit."""
    if not 0<=f<=target:
        raise ValueError('Bad precision')
    shift = target-f
    p = encoded(a>>shift,b>>shift,f)
    if not shift:
        return p,FIXED(p,old)
    limit = int(a[old]+b[old])>>shift if old<len(a) else None
    return p,challenger(p,old,limit)


def predicate(a,b,target,f,old):
    n = len(a)
    size = 1<<(n-1).bit_length()
    result = np.zeros(size,bool)
    if old>=n:
        result[:n] = True
    elif f==target:
        v = a+b
        result[:n] = (v<v[old]) | ((v==v[old]) & (np.arange(n)<old))
    else:
        s = target-f
        result[:n] = ((a>>s)+(b>>s))<=((a[old]+b[old])>>s)
        result[old] = False
    return result


def validate(a,b,target,f,old):
    p,c = make_phase(a,b,target,f,old)
    operands(p,c)
    mask = execute(c)
    np.testing.assert_array_equal(mask,predicate(a,b,target,f,old))
    if np.any(predicate(a,b,target,target,old)&~mask):
        raise ArithmeticError('Lost a possible winner')
    return mask,phase_stats(c),c
