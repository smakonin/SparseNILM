"""Three-round SparseNILM feedback test. This module has no network or submission code."""
from dataclasses import dataclass
from pathlib import Path
from functools import lru_cache
from math import ceil
import json
import numpy as np
from oracle9 import candidates,compress,predicate
from encoding import load

# Two orderings were selected before the device run. Frequencies do not weight this test.
INPUTS=(('paper_02',36,37,0,3,1),('week_19',516,511,3,0,2))
ARMS=('adaptive','hold2','uniform','point')
SEED=2026121702
SHOTS=2048

@dataclass(frozen=True)
class Example:
    case: str
    x: int
    y: int
    old: int
    win: int
    loss: int
    a: tuple
    b: tuple
    destinations: tuple

    def key(self,j):
        return self.a[j]+self.b[j],j

    def marked(self,old,f):
        return tuple(np.flatnonzero(predicate(np.array(self.a),np.array(self.b),21,f,old)).tolist())

@lru_cache(None)
def example(index):
    case,x,y,old,win,loss=INPUTS[index]
    model,_=load(case)
    a,b,dst,raw=candidates(model,x,y)
    a,b=compress(a,21),compress(b,21)
    inst=Example(case,x,y,old,win,loss,tuple(map(int,a)),tuple(map(int,b)),tuple(map(int,dst)))
    if (len(a)!=4 or inst.marked(old,21)!=(win,) or inst.marked(old,2)!=tuple(sorted((win,loss)))
        or inst.marked(old,4)!=(win,) or inst.marked(win,2) or inst.marked(win,4)
        or raw.argmax()!=win or not inst.key(win)<inst.key(old)<inst.key(loss)
        or dst[win]==dst[old] or not np.array_equal(a[:2],a[2:])):
        raise ValueError('The preselected four-entry list changed')
    return inst

def plan():
    tests=[(i,arm) for i in range(2) for arm in ARMS]
    return [tests[int(i)] for i in np.random.default_rng(SEED).permutation(len(tests))]

def decision(inst,arm,history):
    """Two verification steps. k for round three uses the carried controller state."""
    if arm not in ARMS or not 0<=history<16:
        raise ValueError('Unknown arm or history')
    i,f,m=inst.old,2,1.
    for draw,u in ((history&3,.25),(history>>2,.75)):
        if inst.key(draw)<inst.key(i):
            i,m=draw,1.
        elif arm!='hold2' and draw in inst.marked(i,f):
            # No further promotion is possible for the selected cases.
            if f!=2:raise ValueError('Unexpected second promotion')
            f,m=4,1.
        else:
            m=min(2.,1.2*m)
        k=int(u*ceil(m))
        if u==.25 and k!=0:raise ValueError('The second draw must be uniform')
    tag=int(i==inst.win)+2*int(f==4)
    return i,f,k,tag

def prediction(inst,arm,history):
    i,f,k,tag=decision(inst,arm,history)
    if arm=='uniform':marked=()
    elif arm=='point':marked=(inst.win,)
    else:marked=inst.marked(i,f) if k else ()
    signs=np.array([-1 if j in marked else 1 for j in range(4)],float)
    p=(2*signs.mean()-signs)**2/4
    return tag,p

def trial(index,arm,*,mid=False,name='trial'):
    """Compile the decision table into mutually exclusive branches with two witness bits.

    The first two Grover powers are both zero on the prescribed length draws.
    The two independent address pairs can therefore be sampled together.
    A branch runs a complete third round on a fresh three-qubit register.
    """
    from qiskit import QuantumCircuit,QuantumRegister,ClassicalRegister
    from fez9 import small,point,grover
    inst=example(index)
    wires=QuantumRegister(9,'q')
    draws=ClassicalRegister(4,'draws')
    result=ClassicalRegister(4,'result')
    qc=QuantumCircuit(wires,draws,result,name=name)
    qc.h(range(4))
    for j in range(4):
        if mid:
            from qiskit_ibm_runtime.circuit import MidCircuitMeasure
            qc.append(MidCircuitMeasure(),[j],[draws[j]])
        else:qc.measure(j,draws[j])
    qc.barrier()
    for h in range(16):
        i,f,k,tag=decision(inst,arm,h)
        with qc.if_test((draws,h)):
            if tag&1:qc.x(4)
            if tag&2:qc.x(5)
            if arm=='point' or (arm in ('adaptive','hold2') and k):
                if arm=='point':
                    phase=QuantumCircuit(3)
                    point(phase,inst.win)
                else:
                    phase=small(np.array(inst.a),np.array(inst.b),f,i)
                third=grover(phase,False)
                for op in third.data:
                    qc.append(op.operation,[6+third.find_bit(q).index for q in op.qubits])
            else:
                qc.h([6,7])
    qc.barrier()
    qc.measure([6,7,4,5],result)
    return qc

def check_ideal(qc,index,arm):
    """Check every path, initial history law and final address/tag ordering including routing."""
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
    inst=example(index)
    expect={h:prediction(inst,arm,h) for h in range(16)}
    first,last,blocks=[],[],{}
    initial=[]
    for op in qc.data:
        name=op.operation.name
        qs=tuple(qc.find_bit(q).index for q in op.qubits)
        cs=tuple(qc.find_bit(c).index for c in op.clbits)
        if name=='barrier':continue
        if name in ('measure_2','measure'):
            if cs[0]<4:
                if blocks:raise ValueError('Late mid-circuit measurement')
                first.append((cs[0],qs[0]))
            else:last.append((cs[0],qs[0]))
        elif name=='if_else':
            reg,h=op.operation.condition
            if reg.name!='draws' or len(reg)!=4 or len(first)!=4 or len(op.operation.blocks)!=1 or h in blocks:
                raise ValueError('Unexpected branch condition')
            branch=op.operation.blocks[0]
            blocks[h]=[(g.operation,tuple(qs[branch.find_bit(q).index] for q in g.qubits))
                       for g in branch.data if g.operation.name!='barrier']
        elif not blocks and not set(qs)&{q for c,q in first}:
            initial.append((op.operation,qs))
        else:raise ValueError(('Unexpected operation',name,qs))
    if set(blocks)!=set(range(16)) or sorted(c for c,q in first+last)!=list(range(8)):
        raise ValueError('Missing decision or measurement')
    first=[q for _,q in sorted(first)]
    last=[q for _,q in sorted(last)]
    if len(set(first+last))!=8:raise ValueError('Overlapping measurements')
    def distribution(operations,obs):
        active=sorted(set(obs)|{q for _,qs in operations for q in qs})
        if len(active)>9:raise ValueError('Routing used an unexpected ancillary qubit')
        tiny=QuantumCircuit(len(active))
        for op,qs in operations:
            if op.name not in ('sx','rz','x','h','cx','cz','rccx','id','delay'):
                raise ValueError(op.name)
            tiny.append(op,[active.index(q) for q in qs])
        return Statevector.from_instruction(tiny).probabilities([active.index(q) for q in obs])
    if not all(set(qs)<=set(first) for _,qs in initial):raise ValueError('Initial state')
    np.testing.assert_allclose(distribution(initial,first),np.ones(16)/16,atol=1e-10,rtol=0)
    costs=[]
    for h,ops in sorted(blocks.items()):
        if any(set(qs)&set(first) for _,qs in ops):raise ValueError('Reused mid-circuit qubit')
        tag,p=expect[h]
        predicted=np.zeros(16)
        predicted[4*tag:4*tag+4]=p
        np.testing.assert_allclose(distribution(ops,last),predicted,atol=1e-10,rtol=0)
        costs.append(sum(g.name=='cz' for g,_ in ops))
    return dict(first=first,last=last,cz=costs)

def read_counts(pub,shots=SHOTS):
    """Read joint outcomes without discarding noisy tags or terminal addresses."""
    a,b=pub.data.draws,pub.data.result
    if any(d.num_shots!=shots or d.num_bits!=4 for d in (a,b)):raise ValueError('Shot shape')
    counts=np.zeros((16,16),dtype=int)
    for h,o in zip(a.get_bitstrings(),b.get_bitstrings(),strict=True):
        counts[int(h,2),int(o,2)]+=1
    if counts.sum()!=shots:raise ValueError('Missing shots')
    return counts
