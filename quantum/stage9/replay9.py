"""Check the frozen circuits and controls on a local statevector. No network."""
import argparse
import json
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit, qasm2
from qiskit.quantum_info import Statevector

from audit9 import hardware, table, verify
from oracle9 import candidates, compress, predicate
from encoding import load


def replay(root):
    result = hardware(root)
    model = load('paper_02')[0]
    examples = json.loads((root/'fez'/'fez.json').read_text())['examples']
    for item in examples:
        x,y,old,probe = (item[k] for k in ('x','y','old','probe'))
        a,b,dst,original = candidates(model,x,y)
        a,b = compress(a,21),compress(b,21)
        for array,k in [(a,'prefix'),(b,'link'),(dst,'destinations')]:
            np.testing.assert_array_equal(array,item[k])
        verify(int(original.argmax())==int((a+b).argmin())==old,'incumbent')
        for bits in (2,4):
            np.testing.assert_array_equal(np.flatnonzero(predicate(a,b,21,bits,old)),
                                          [probe] if bits==2 else [])
    for r in table(root/'hardware','counts'):
        name = f"routed_{int(r['index']):02}.qasm"
        qc = qasm2.load(str(root/'hardware'/name),custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
        used = sorted({qc.find_bit(q).index for op in qc.data for q in op.qubits})
        verify(set(used)<={2,3,4},'unexpected mapping')
        small = QuantumCircuit(len(used))
        wires = {}
        for op in qc.data:
            ids = [used.index(qc.find_bit(q).index) for q in op.qubits]
            if op.operation.name=='measure':
                wires[qc.find_bit(op.clbits[0]).index] = ids[0]
            else:
                small.append(op.operation,ids)
        verify([used[wires[k]] for k in (0,1)]==json.loads(r['measured']),'measurement order')
        actual = Statevector.from_instruction(small).probabilities([wires[0],wires[1]])
        mark = r['mode']=='point' or (r['mode']=='specialized' and r['f']=='2')
        expected = np.eye(4)[int(r['probe'])] if mark else np.full(4,.25)
        np.testing.assert_allclose(actual,expected,atol=1e-10,rtol=0)
    print('All 12 routed distributions and both original predicates checked.',result)


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'pilot')
    replay(ap.parse_args().out)
