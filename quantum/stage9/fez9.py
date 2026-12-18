"""Local Fez compilation only. This script has no account or submission code."""
import argparse
import json
from pathlib import Path
import numpy as np
import qiskit
from qiskit import QuantumCircuit,transpile,qasm2
from qiskit.quantum_info import Statevector
from qiskit_ibm_runtime.fake_provider import FakeFez
from qiskit_aer import AerSimulator

from oracle9 import candidates,compress,make_phase,predicate,save,SEED
from encoding import load

EXAMPLES = ((39,42,3),(43,41,0))
SHOTS = 8192


def toggle(qc,truth):
    """Two-bit XOR lookup for one right-factor range test."""
    v00,v01,v10,v11 = map(bool,truth)
    if v00:
        qc.x(2)
    if v00^v01:
        qc.cx(0,2)
    if v00^v10:
        qc.cx(1,2)
    if v00^v01^v10^v11:
        qc.rccx(0,1,2)


def point(qc,old):
    for k in range(2):
        if not (old>>k)&1:
            qc.x(k)
    qc.cz(0,1)
    for k in range(2):
        if not (old>>k)&1:
            qc.x(k)


def small(a,b,f,old):
    """Specialization for four addresses with a left factor controlled by bit 0."""
    if len(a)!=4 or len(b)!=4 or not 0<=old<4 or not 0<=f<21:
        raise ValueError('Use a four-entry coarse comparison')
    shift = 21-f
    left,right = a>>shift,b>>shift
    if not np.array_equal(left[:2],left[2:]):
        raise ValueError('The left factor needs the high address bit')
    bound = int(a[old]+b[old])>>shift
    qc = QuantumCircuit(3)
    for j in range(2):
        test = QuantumCircuit(3)
        toggle(test,right<=bound-left[j])
        qc.compose(test,inplace=True)
        if j==0:
            qc.x(0)
        qc.cz(0,2)
        if j==0:
            qc.x(0)
        qc.compose(test.inverse(),inplace=True)
    point(qc,old)
    return qc


def grover(phase,measure=True):
    qc = QuantumCircuit(phase.num_qubits,2)
    qc.h([0,1])
    qc.compose(phase,inplace=True)
    qc.h([0,1])
    qc.x([0,1])
    qc.cz(0,1)
    qc.x([0,1])
    qc.h([0,1])
    if measure:
        qc.measure([0,1],[0,1])
    return qc


def native(qc,backend,seed):
    return transpile(qc,backend=backend,optimization_level=3,
                     seed_transpiler=seed,num_processes=1)


def run(folder):
    folder.mkdir(parents=True,exist_ok=True)
    model,_ = load('paper_02')
    backend = FakeFez()
    sim = AerSimulator.from_backend(backend,method='density_matrix',
                                    max_parallel_threads=1,enable_truncation=True)
    rows,manifest = [],[]
    for x,y,old in EXAMPLES:
        a,b,dst,raw = candidates(model,x,y)
        a,b = compress(a,21),compress(b,21)
        marked = np.flatnonzero(predicate(a,b,21,2,old))
        if len(marked)!=1 or raw.argmax()!=old:
            raise ArithmeticError('Pilot input changed')
        probe = int(marked[0])
        manifest.append(dict(x=x,y=y,old=old,probe=probe,prefix=a.tolist(),
                             link=b.tolist(),destinations=dst.tolist()))
        for f in (2,4):
            mask = predicate(a,b,21,f,old)
            phase = small(a,b,f,old)
            init = QuantumCircuit(3)
            init.h([0,1])
            init.compose(phase,inplace=True)
            state = Statevector.from_instruction(init).data
            np.testing.assert_allclose(state,np.r_[np.where(mask,-.5,.5),np.zeros(4)],atol=1e-12)
            _,full = make_phase(a,b,21,f,old)
            raw_native = native(grover(full.as_qiskit()),backend,SEED)
            controls = {'specialized':phase,'uniform':QuantumCircuit(3),'point':QuantumCircuit(3)}
            point(controls['point'],probe)
            for label,circuit in controls.items():
                ideal = Statevector.from_instruction(grover(circuit,False)).probabilities([0,1])
                qc = grover(circuit)
                # Standard basis exports avoid qasm2 custom relative-phase gates.
                standard = transpile(qc,basis_gates=['u','cx'],optimization_level=0,
                                     num_processes=1,seed_transpiler=SEED)
                stem = f'{x}_{y}_{f}_{label}'
                qasm2.dump(standard,str(folder/(stem+'.qasm')))
                for repeat in range(3):
                    seed = SEED+repeat
                    mapped = native(qc,backend,seed)
                    if len({q for op in mapped.data for q in op.qubits})>10:
                        raise ArithmeticError('Unexpected routing width')
                    simresult = sim.run(mapped,shots=SHOTS,seed_simulator=seed+100*f+x).result()
                    counts = simresult.get_counts()
                    rows.append(dict(x=x,y=y,old=old,f=f,mode=label,seed=seed,probe=probe,
                        ideal=ideal[probe],simulated=counts.get(format(probe,'02b'),0)/SHOTS,
                        shots=SHOTS,cz=mapped.count_ops().get('cz',0),depth=mapped.depth(),
                        general_cz=raw_native.count_ops().get('cz',0),
                        general_depth=raw_native.depth(),general_width=full.n,
                        **{'n'+format(i,'02b'):counts.get(format(i,'02b'),0) for i in range(4)}))
            print(x,y,f,raw_native.count_ops().get('cz',0),flush=True)
    save(folder/'fez.csv',rows)
    (folder/'fez.json').write_text(json.dumps(dict(backend='FakeFez',physical_job=False,
        snapshot=backend.properties().last_update_date.isoformat(),qiskit=qiskit.__version__,
        examples=manifest),indent=2)+'\n')


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('output'))
    run(ap.parse_args().out)
