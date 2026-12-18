"""Alternative exact reads for Stage 5 log-domain Viterbi reductions."""
from collections import defaultdict
from functools import partial
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'stage6'))
from boundary import SEED, cap, save, use_search
from trellis import problem, compiler
from gates import add, compile_oracle
from access import unary


def one_hot(c, address, name):
    """Split a live flag into its two children in place. Leave flags for inverse."""
    flags = c.alloc(name, 1 << len(address))
    c.gate('x', flags[0])
    for bit, control in enumerate(address):
        for j in range(1 << bit):
            high = flags[j + (1 << bit)]
            c.gate('ccx', control, flags[j], high)
            c.gate('cx', high, flags[j])
    return flags


def indices(word):
    while word:
        bit = word & -word
        yield bit.bit_length()-1
        word ^= bit


def xor_columns(c, flags, outputs, rows, group, scratch):
    """A subset of high-address flags drives every output with that pattern.

    Visit requested subsets in binary reflected Gray order, skipping empty
    stops. Use direct CXs if the walk would cost more. No cursor survives.
    """
    for start in range(0, len(flags), group):
        chunk = rows[start:start+group]
        masks = defaultdict(int)
        for j, word in enumerate(chunk):
            for bit in indices(word):
                masks[bit] |= 1 << j
        targets = defaultdict(list)
        for bit, mask in masks.items():
            targets[mask].append(outputs[bit])
        walk = [i ^ (i >> 1) for i in range(1 << len(chunk))]
        path = [0] + [mask for mask in walk if mask in targets] + [0]
        steps = sum((a ^ b).bit_count() for a,b in zip(path,path[1:]))
        if steps + len(masks) >= sum(m.bit_count() for m in masks.values()):
            for bit, mask in masks.items():
                for j in indices(mask):
                    c.gate('cx', flags[start+j], outputs[bit])
            continue
        for a,b in zip(path,path[1:]):
            for j in indices(a ^ b):
                c.gate('cx', flags[start+j], scratch)
            for target in targets.get(b, ()):
                c.gate('cx', scratch, target)


def banked(c, address, data, table, tmp, *, bits, group=6):
    """Decode high rows once and route low slots with a controlled swap tree."""
    if bits < 0 or not 1 <= group <= 10:
        raise ValueError('Invalid bank or parity group')
    size = 1 << len(address)
    rows = list(map(int, table))
    if len(rows)>size or any(v<0 or v.bit_length()>len(data) for v in rows):
        raise ValueError('ROM overflow')
    rows += [0]*(size-len(rows))
    bits = min(bits, len(address))
    slots = 1 << bits
    common = possible = rows[0]
    for v in rows:
        common &= v
        possible |= v
    for j in indices(common):
        c.gate('x', data[j])
    varying = list(indices(possible ^ common))
    if not varying:
        return
    width = len(varying)
    bank = tuple(data[j] for j in varying) + c.alloc('slots', width*(slots-1))
    flags = one_hot(c, address[bits:], 'rows')
    words = [sum(((v >> j)&1) << k for k,j in enumerate(varying)) for v in rows]
    blocks = [sum(w << (j*width) for j,w in enumerate(words[i:i+slots]))
              for i in range(0,size,slots)]
    xor_columns(c, flags, bank, blocks, group, tmp[0])
    for k, control in enumerate(address[:bits]):
        stride = 1 << k
        for base in range(0,slots,2*stride):
            for j in range(width):
                a,b = bank[base*width+j],bank[(base+stride)*width+j]
                c.gate('cx', a,b)
                c.gate('ccx', control,b,a)
                c.gate('cx', a,b)


def xor_tree(c, address, data, table, tmp):
    """Choose 0, 1 or either for each internal bit by bottom-up parsimony.

    Minimize data-bit changes on this fixed binary tree. This does not
    minimize the cost of the shared control logic over all possible trees.
    """
    size,mask = 1<<len(address),(1<<len(data))-1
    rows = list(map(int,table))
    if len(rows)>size or any(v<0 or v>mask for v in rows):
        raise ValueError('ROM overflow')
    rows += [0]*(size-len(rows))
    ones = [0]*size + rows
    zeros = [0]*size + [mask ^ v for v in rows]
    branch = [False]*(2*size)
    for k in range(size-1,0,-1):
        l,r = 2*k,2*k+1
        # A value is forced if one child forces it and neither opposes it.
        ones[k] = (ones[l]|ones[r]) & ~(zeros[l]|zeros[r])
        zeros[k] = (zeros[l]|zeros[r]) & ~(ones[l]|ones[r])
        branch[k] = branch[l] or branch[r] or ones[l]!=ones[r]

    def visit(k, level, flag, parent):
        value = (parent | ones[k]) & ~zeros[k]
        for bit in indices(value ^ parent):
            if flag is None:
                c.gate('x', data[bit])
            else:
                c.gate('cx',flag,data[bit])
        if not branch[k]:
            return
        lo,hi = 2*k,2*k+1
        q = address[-1-level]
        def needed(j):
            return branch[j] or ones[j]!=value
        if flag is None:
            visit(hi,level+1,q,value)
            if needed(lo):
                c.gate('x',q)
                visit(lo,level+1,q,value)
                c.gate('x',q)
            return
        t = tmp[level-1]
        if not needed(hi):
            c.gate('x',q)
            c.gate('ccx',flag,q,t)
            visit(lo,level+1,t,value)
            c.gate('ccx',flag,q,t)
            c.gate('x',q)
            return
        c.gate('ccx',flag,q,t)
        visit(hi,level+1,t,value)
        if needed(lo):
            c.gate('cx',flag,t)
            visit(lo,level+1,t,value)
            c.gate('cx',flag,t)
        c.gate('ccx',flag,q,t)
    visit(1,0,None,0)


def fit(values):
    """Exact affine integer cost on the original contiguous addresses."""
    if not len(values):
        raise ValueError('Empty list')
    origin = int(values[0])
    delta = tuple(int(values[1<<i])-origin for i in range((len(values)-1).bit_length()))
    # Removing the low set bit always maps to another supported address.
    for j in range(1,len(values)):
        low = j & -j
        if int(values[j])-int(values[j-low]) != delta[low.bit_length()-1]:
            return None
    return origin,delta


def generate(c, addr, data, model, tmp):
    """Generate an affine word on clean data, modulo 2**width on padding."""
    origin, delta = model
    width = len(data)
    base = origin + sum(min(0,d) for d in delta)
    for k in indices(base % (1<<width)):
        c.gate('x', data[k])
    for bit, d in zip(addr,delta,strict=True):
        if not d:
            continue
        low = (abs(d) & -abs(d)).bit_length()-1
        n = width-low
        if d < 0:
            c.gate('x', bit)
        if n == 1:
            c.gate('cx', bit,data[low])
        else:
            # Reuse the clean comparator wires, supplement for score export.
            work = tmp + c.registers.get('extra', ())
            if len(work) < n+1:
                raise ValueError('Insufficient affine workspace')
            start = len(c.ops)
            for j in indices(abs(d) >> low):
                c.gate('cx', bit,work[j])
            stop = len(c.ops)
            add(c,work[:n],data[low:],work[n])
            c.undo(start,stop)
        if d < 0:
            c.gate('x', bit)


def generate_blocks(c, addr, data, model, tmp):
    """Sum at most five address bits per partial table. Never mix operands."""
    origin,delta = model
    w = len(data)
    base = origin + sum(min(0,d) for d in delta)
    groups = max(1,(len(addr)+4)//5)
    for g in range(groups):
        lo,hi = len(addr)*g//groups,len(addr)*(g+1)//groups
        controls = addr[lo:hi]
        words = [base if g==0 else 0]
        for d in delta[lo:hi]:
            words = [x-min(0,d) for x in words]+[x+max(0,d) for x in words]
        if g==0:
            unary(c,controls,data,[v%(1<<w) for v in words],tmp)
            continue
        mask = 0
        for v in words:
            mask |= v
        if not mask:
            continue
        offset = (mask & -mask).bit_length()-1
        if offset >= w:
            continue
        n = w-offset
        work = tmp+c.registers['extra']
        start = len(c.ops)
        unary(c,controls,work[:n],[(v>>offset)%(1<<n) for v in words],work[n:])
        stop = len(c.ops)
        add(c,work[:n],data[offset:],work[n])
        c.undo(start,stop)


def structured(c, addr, data, table, tmp, *, blocks=False):
    """Generate the factors that fit. Read everything else from packed QROM."""
    w = (len(data)-1)//2
    valid = 1 << (2*w)
    if any(not v & valid for v in table):
        raise ValueError('Use a contiguous supported predecessor list')
    left = fit([v & ((1<<w)-1) for v in table])
    right = fit([(v>>w) & ((1<<w)-1) for v in table])
    residual = list(table)
    if left or right:
        c.alloc('extra',max(0,w+(4 if blocks else 1)-len(tmp)))
    build = generate_blocks if blocks else generate
    for start, model in [(0,left),(w,right)]:
        if model:
            build(c,addr,data[start:start+w],model,tmp)
            mask = ((1<<w)-1)<<start
            residual = [v & ~mask for v in residual]
    if blocks and (left is None) != (right is None):
        banked(c,addr,data,residual,tmp,bits=2)
    else:
        unary(c,addr,data,residual,tmp)


LAYOUTS = ('packed','block4','tree','row','bank2','bank4','bank8','bank16','structured','partials')


def make_layout(name):
    if name in ('packed','block4'):
        return compiler(name)
    if name not in LAYOUTS:
        raise ValueError(name)
    if name == 'tree':
        reader = xor_tree
    elif name == 'partials':
        reader = partial(structured,blocks=True)
    elif name == 'structured':
        reader = structured
    else:
        bits = 0 if name=='row' else int(name[4:]).bit_length()-1
        reader = partial(banked,bits=bits)
    return partial(compile_oracle,reader=reader,packed=True)
