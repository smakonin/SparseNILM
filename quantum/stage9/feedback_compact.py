"""Factor the 16 reachable feedback paths into at most four binary conditions.

The returned circuit has no cloud dependency when using ordinary measurements.
All control expressions use measured bits. There is no postselection.
"""
import numpy as np
from feedback9 import ARMS,example,decision,prediction
from qiskit import QuantumCircuit,QuantumRegister,ClassicalRegister
from qiskit.circuit.classical import expr
from qiskit.quantum_info import Statevector

def trial(index,arm,*,mid=False,name='trial'):
    from fez9 import small,point
    if arm not in ARMS:raise ValueError(arm)
    inst=example(index)
    if (inst.win,inst.loss) not in ((3,1),(0,2)):raise ValueError('Unexpected bit order')
    q=QuantumRegister(9,'q')
    draws=ClassicalRegister(4,'draws')
    result=ClassicalRegister(4,'result')
    qc=QuantumCircuit(q,draws,result,name=name)
    qc.h(range(4))
    for j in range(4):
        if mid:
            from qiskit_ibm_runtime.circuit import MidCircuitMeasure
            qc.append(MidCircuitMeasure(),[j],[draws[j]])
        else:qc.measure(j,draws[j])
    qc.barrier()
    AND,OR,NOT=expr.bit_and,expr.bit_or,expr.bit_not
    a,b,c,d=[k if inst.win==3 else NOT(k) for k in draws]
    # On both lists, after relabeling, 11 is the winner and 01 the false positive.
    # The first and second history codes have low bits a,c and high bits b,d.
    win2=AND(c,d)
    win=OR(AND(a,b),win2)
    loss1=AND(a,NOT(b))
    promoted=OR(loss1,AND(NOT(a),AND(c,NOT(d))))
    promoted_search=AND(loss1,NOT(win2))
    original_search=NOT(OR(a,c)) if arm=='adaptive' else NOT(win)
    with qc.if_test(win):qc.x(4)
    if arm!='hold2':
        with qc.if_test(promoted):qc.x(5)
    qc.h([6,7])
    if arm in ('adaptive','hold2'):
        with qc.if_test(original_search):
            qc.compose(small(np.array(inst.a),np.array(inst.b),2,inst.old),[6,7,8],inplace=True)
        if arm=='adaptive':
            with qc.if_test(promoted_search):
                qc.compose(small(np.array(inst.a),np.array(inst.b),4,inst.old),[6,7,8],inplace=True)
    if arm=='point':
        positive=QuantumCircuit(3)
        point(positive,inst.win)
        qc.compose(positive,[6,7,8],inplace=True)
    # In the remaining branches a zero-power step or an empty predicate yields
    # the uniform state. A shared diffusion changes it by a global phase only.
    if arm!='uniform':
        qc.h([6,7])
        qc.x([6,7])
        qc.cz(6,7)
        qc.x([6,7])
        qc.h([6,7])
    qc.barrier()
    qc.measure([6,7,4,5],result)
    return qc

def condition(qc,e,h):
    """Independent Boolean interpreter, also used after serialization and routing."""
    if isinstance(e,expr.Var):
        pos=qc.find_bit(e.var).index
        if pos>=4:raise ValueError('Predicate uses output')
        return bool(h>>pos&1)
    if isinstance(e,expr.Unary) and e.op.name=='BIT_NOT':
        return not condition(qc,e.operand,h)
    if isinstance(e,expr.Binary):
        u=condition(qc,e.left,h)
        v=condition(qc,e.right,h)
        if e.op.name=='BIT_AND':return u and v
        if e.op.name=='BIT_OR':return u or v
    raise TypeError(str(e))

def check_ideal(qc,index,arm):
    """Compare all outcomes and observables with the original unfactored controller."""
    inst=example(index)
    first,last,initial,after=[],[],[],[]
    started=False
    for op in qc.data:
        name=op.operation.name
        qs=tuple(qc.find_bit(q).index for q in op.qubits)
        cs=tuple(qc.find_bit(c).index for c in op.clbits)
        if name=='barrier':continue
        if name in ('measure_2','measure'):
            if cs[0]<4:
                if started:raise ValueError('Late mid-circuit measurement')
                first.append((cs[0],qs[0]))
            else:last.append((cs[0],qs[0]))
        elif name=='if_else':
            if len(first)!=4 or len(op.operation.blocks)!=1:raise ValueError('Branches')
            block=op.operation.blocks[0]
            body=[(g.operation,tuple(qs[block.find_bit(q).index] for q in g.qubits))
                  for g in block.data if g.operation.name!='barrier']
            after.append((op.operation.condition,body))
            started=True
        elif len(first)<4:initial.append((op.operation,qs))
        elif not last:after.append((None,[(op.operation,qs)]))
        else:raise ValueError('Operation after readout')
    if sorted(c for c,q in first+last)!=list(range(8)):raise ValueError('Measurements')
    first=[q for _,q in sorted(first)]
    last=[q for _,q in sorted(last)]
    if len(set(first+last))!=8:raise ValueError('Overlapping measurements')
    def distribution(ops,measures):
        active=sorted(set(measures)|{q for _,qs in ops for q in qs})
        if len(active)>6:raise ValueError('Routing used too many auxiliaries')
        tiny=QuantumCircuit(len(active))
        for op,qs in ops:
            if op.name not in ('sx','rz','x','h','cx','cz','rccx','id','delay'):
                raise ValueError(op.name)
            tiny.append(op,[active.index(q) for q in qs])
        return Statevector.from_instruction(tiny).probabilities([active.index(q) for q in measures])
    if not all(set(w)<=set(first) for _,w in initial):raise ValueError('Bad preparation')
    np.testing.assert_allclose(distribution(initial,first),np.ones(16)/16,atol=1e-10,rtol=0)
    cz=[]
    for h in range(16):
        ops=[op for e,body in after if e is None or condition(qc,e,h) for op in body]
        if any(set(w)&set(first) for _,w in ops):raise ValueError('Mid-circuit reuse')
        tag,p=prediction(inst,arm,h)
        # A separate check of the two state fields and the only amplifying histories.
        j,k=h&3,h>>2
        better=inst.win in (j,k)
        conflict=(j==inst.loss or (j!=inst.win and k==inst.loss)) and arm!='hold2'
        active=arm=='point' or (arm=='adaptive' and j==inst.loss and k!=inst.win)
        if tag!=int(better)+2*int(conflict) or p[inst.win]!=(1. if active else .25):
            raise ValueError('Independent prediction disagrees')
        goal=np.zeros(16)
        goal[4*tag:4*tag+4]=p
        np.testing.assert_allclose(distribution(ops,last),goal,atol=1e-10,rtol=0)
        cz.append(sum(op.name=='cz' for op,_ in ops))
    return dict(first=first,last=last,cz=cz)
