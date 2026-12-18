"""A writable register file with a fixed, reversible one-hot read network."""
import argparse
from functools import partial
from pathlib import Path

import numpy as np

from layouts import indices, one_hot, problem, save
from gates import Circuit, basis, bits, compile_oracle, execute
from trellis import Problem
from refresh import balanced
from factors import path
from run import phase_stats
from cost import observed_row


class Fixed(Problem):
    """Stable wiring across time. A full word fits in 32 bits in these examples."""
    @property
    def work_bits(self):
        if super().work_bits>32:
            raise OverflowError('This memory has 32-bit operands and sum')
        return 32


def fixed(a,b):
    p = problem(a,b)
    return Fixed(p.spec,p.source,p.right,p.left,p.present)


def register_read(c,address,data,table,tmp):
    """Read a pair of writable 32-bit words. Only the row count is hardwired."""
    rows = one_hot(c,address,'select')
    memory = c.alloc('memory',64*len(table))
    for j in range(len(table)):
        for k,q in enumerate(data[:-1]):
            c.gate('ccx',rows[j],memory[64*j+k],q)
        if len(table)!=len(rows):
            c.gate('cx',rows[j],data[-1])
    if len(table)==len(rows):
        c.gate('x',data[-1])


def writes(memory,old,new):
    """X writes toggle only bits that changed, between measured searches."""
    return [('x',memory[64*j+k]) for j,(a,b) in enumerate(zip(old,new,strict=True))
            for k in indices(int(a)^int(b))]


def contents(a,b):
    return [int(x) | (int(y)<<32) for x,y in zip(a,b,strict=True)]


make = partial(compile_oracle,reader=register_read,packed=True)


def replay(label,records):
    """Run consecutive score queries on the very same memory and address wires.

    The audit copies each clean output to distinct wires by remapping its
    targets. These extra output registers are only for inspecting the run.
    """
    records = list(records)
    n = len(records[0][2])
    p = fixed(*records[0][2:4])
    template = make(p)
    mem = template.registers['memory']
    combined = Circuit(template.n,[],template.registers.copy())
    out = template.registers['output'] + template.registers['supported']
    zeros = old = [0]*n
    results,outputs = [],[]
    for step,y,a,b,_,win in records:
        p = fixed(a,b)
        if len(a)!=n:
            raise ValueError('Row count changed')
        if int((a+b).argmin())!=win:
            raise ArithmeticError('Incorrect reference winner')
        new = contents(a,b)
        change = writes(mem,old,new)
        combined.ops.extend(change)
        targets = combined.alloc('audit'+str(step),len(out))
        outputs.append((targets,p.reference()))
        mapping = dict(zip(out,targets,strict=True))
        for op in template.ops:
            if op[-1] in mapping:
                op = op[:-1]+(mapping[op[-1]],)
            combined.ops.append(op)
        # Wrap one phase in load/unload gates for a zero-initialized test.
        # They are not charged per phase in the persistent-memory model.
        phase = make(p,0)
        s = phase_stats(phase)
        init = writes(phase.registers['memory'],zeros,new)
        phase.ops = init+phase.ops+init[::-1]
        np.testing.assert_array_equal(execute(phase),p.better_mask(0))
        expected = 2*(7*(p.size-1)+6*64*n+(n if p.size!=n else 0))
        if s['rom_cx_equivalent']!=expected:
            raise ArithmeticError('Read count mismatch')
        results.append(dict(sample=label,n=n,step=step,observation=y,
                            initial=int(old is zeros),writes_x=len(change),memory_bits=len(mem),
                            phase_qubits=phase.n,read_cx=expected,phase_cx=s['cx_equivalent'],
                            phase_depth=s['depth'],winner=win))
        old = new
    combined.ops.extend(writes(mem,old,zeros))
    wires,sign = basis(combined)
    if sign:
        raise ArithmeticError('Unexpected phase')
    for name,reg in combined.registers.items():
        if name=='address':
            for j,t in enumerate(reg):
                np.testing.assert_array_equal(bits(wires[t],p.size),(np.arange(p.size)>>j)&1)
        elif not name.startswith('audit') and any(wires[t] for t in reg):
            raise ArithmeticError('Dirty '+name)
    for dest,(word,valid) in outputs:
        np.testing.assert_array_equal(bits(wires[dest[-1]],p.size),valid)
        for j,t in enumerate(dest[:-1]):
            np.testing.assert_array_equal(bits(wires[t],p.size),((word*valid)>>j)&1)
    return results


def main(folder):
    folder.mkdir(parents=True,exist_ok=True)
    a,b = observed_row()
    rows = replay('paper_15',[(1,'',a,b,'',int((a+b).argmin()))])
    rows.extend(replay('balanced',balanced(512)))
    for label in ('independent','mixed'):
        rows.extend(replay(label,path(512,label=='mixed')[0]))
    save(folder/'resident.csv',rows)


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('output'))
    main(ap.parse_args().out)
