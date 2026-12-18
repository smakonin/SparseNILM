"""Independent Qiskit Aer cross-check of complete phase and diffusion circuits."""
import argparse
import json
from pathlib import Path

import numpy as np
import qiskit
from qiskit import qasm2, transpile
from qiskit.quantum_info import Pauli
from qiskit_aer import AerSimulator
import qiskit_aer

from encoding import Spec, load, prepare
from gates import compile_oracle
from qsv import statevector


def check(case, x, y, old, spec, folder):
    model, n = load(case)
    p = prepare(model, n, x, y, spec)
    return check_problem(p, old, compile_oracle, case, x, y, folder)


def check_problem(p, old, make, case, x, y, folder, label=''):
    spec = p.spec
    phase = make(p, old)
    logical = phase.as_qiskit()
    synthesis = transpile(logical, basis_gates=['x','h','t','tdg','cx'], optimization_level=0,
                           seed_transpiler=7, num_processes=1)
    stats = phase.stats()
    if synthesis.count_ops()['cx'] != stats['cx_equivalent']:
        raise ArithmeticError('Unexpected primitive decomposition')
    qc = logical.copy_empty_like()
    address = list(range(p.addr_bits))
    qc.h(address)
    qc.compose(synthesis, inplace=True)
    # Inversion about the uniform state, up to a global sign.
    qc.h(address)
    qc.x(address)
    qc.h(address[-1])
    qc.mcx(address[:-1], address[-1])
    qc.h(address[-1])
    qc.x(address)
    qc.h(address)
    circuits = transpile(qc, basis_gates=['x','h','t','tdg','cx','rz','sx'], optimization_level=0,
                         seed_transpiler=7, num_processes=1)
    circuits.save_probabilities(address, label='prob')
    work = list(range(p.addr_bits, phase.n))
    for k in work:
        circuits.save_expectation_value(Pauli('Z'),[k],label=f'z{k}')
    engine = AerSimulator(method='matrix_product_state', matrix_product_state_truncation_threshold=1e-16,
                          max_parallel_threads=1, max_parallel_experiments=1)
    result = engine.run(circuits, shots=1, seed_simulator=17).result()
    if not result.success:
        raise RuntimeError(result.status)
    data = result.data()
    mask = p.better_mask(old)
    ideal = statevector(mask, 1)**2
    error = float(np.abs(np.asarray(data['prob']) - ideal).max())
    dirty = float(max(abs(1-data[f'z{k}'])/2 for k in work))
    if max(error, dirty) > 1e-8:
        raise ArithmeticError((case,error,dirty))
    file = folder / f'{case}_{x}_{y}_{spec.name}_old{old}{label}.qasm'
    qasm2.dump(synthesis, str(file))
    return dict(case=case, previous=x, current=y, incumbent=old, encoding=spec.name,
                qubits=logical.num_qubits, index_qubits=p.addr_bits, marked=int(mask.sum()),
                oracle_gates=dict(synthesis.count_ops()), oracle_depth=synthesis.depth(),
                complete_grover_cx=circuits.count_ops()['cx'], max_probability_error=error,
                max_work_bit_probability_one=dirty, file=file.name)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('output'))
    out=parser.parse_args().out
    out.mkdir(parents=True,exist_ok=True)
    cases = []
    for args in [('week_02',530,574,3,Spec()), ('paper_19',607,607,14,Spec()),
                 ('week_02',530,574,3,Spec('product',32,0))]:
        row=check(*args,out)
        cases.append(row)
        print(row,flush=True)
    (out/'aer.json').write_text(json.dumps(dict(qiskit=qiskit.__version__,aer=qiskit_aer.__version__,
                                                   cases=cases),indent=2)+'\n')
