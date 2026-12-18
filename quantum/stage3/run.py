"""Drive the Stage 2 search with verified reversible phase circuits, locally."""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from encoding import CASES, Spec, load, prepare
from gates import compile_oracle, execute
from qsv import search, statevector


def verify_score(problem, compiler=compile_oracle):
    circuit = compiler(problem)
    words, flags = execute(circuit)
    reference, valid = problem.reference()
    np.testing.assert_array_equal(words, reference * valid)
    np.testing.assert_array_equal(flags, valid)
    return circuit, words, flags


def phase_stats(circuit):
    stats = circuit.stats()
    reads = circuit.sections['edge_read'] + circuit.sections['source_read']
    # The inverse has the same primitive counts in reverse order.
    rom = Counter(op[0] for op in circuit.ops[:reads])
    stats.update(rom_cx_equivalent=2*(rom['cx'] + 6*rom['ccx']),
                 primitive_gates=len(circuit.ops))
    return stats


class CircuitOracle:
    """Simulate one search on a basis-checked phase oracle.

    The classical host retains the incumbent between rounds. Each distinct
    threshold is compiled once. Reusing a verified sign vector only accelerates
    simulation. Resource totals charge the full circuit at every iteration.
    """
    size = 1

    def __init__(self, problem, compiler=compile_oracle):
        self.compiler = compiler
        self.problem = problem
        self.width = problem.size
        self.cache = {}
        self.calls = Counter()
        self.totals = Counter()

    def phase(self, old):
        key = int(old) if self.problem.at(old)[1] else -1
        if key not in self.cache:
            circuit = self.compiler(self.problem, old)
            sign = execute(circuit)
            np.testing.assert_array_equal(sign, self.problem.better_mask(old))
            self.cache[key] = sign, phase_stats(circuit)
        return key, self.cache[key]

    def sample(self, row, incumbent, steps, rng):
        if len(row) != 1:
            raise ValueError('Use one trajectory for gate accounting')
        old, j = int(incumbent[0]), int(steps[0])
        if j:
            key, (mask, stats) = self.phase(old)
            self.calls[key] += j
            for k in ['x', 'cx', 'ccx', 'z', 'cz', 'depth', 'cx_equivalent', 'rom_cx_equivalent']:
                self.totals[k] += j * stats[k]
            amplitudes = statevector(mask, j)
        else:
            amplitudes = np.full(self.width, 1 / math.sqrt(self.width))
        probs = amplitudes**2
        return np.array([rng.choice(self.width, p=probs/probs.sum())], dtype=np.int32)

    def better(self, row, candidate, old):
        a, b = int(candidate[0]), int(old[0])
        x, valid = self.problem.at(a)
        y, supported = self.problem.at(b)
        wins = x < y if self.problem.spec.mode == 'log' else x > y
        return np.array([valid and (not supported or wins or (x == y and a < b))])


def simulate(model, n, x, y, spec, seed, factor):
    p = prepare(model, n, x, y, spec)
    clean, words, supported = verify_score(p)
    oracle = CircuitOracle(p)
    trace = []
    budget = math.ceil(factor * math.sqrt(p.size))
    result, = search(oracle, 1, [budget], np.random.default_rng(seed), trace)
    phases, checks = int(result.phases[0,0]), int(result.checks[0,0])
    if phases != sum(oracle.calls.values()):
        raise ArithmeticError('Missing phase calls')
    winner = int(result.address[0,0])
    # Classical score and exhaustive checks are evaluated after the search.
    edges, exact = model.score(x, y)
    positive = bool(exact.size and exact.max() > 0)
    original = int(exact.argmax()) if positive else None
    eligible = np.flatnonzero(supported)
    quantized = None
    if eligible.size:
        quality = words[eligible] if spec.mode == 'product' else -words[eligible]
        quantized = int(eligible[quality.argmax()])
    chosen = winner if supported[winner] else None
    def details(address):
        if address is None:
            return None
        src, dst = model.address(y, address)
        return dict(address=address, source=src, destination=dst, score_word=int(words[address]),
                    float_score=float(exact[address]))
    # Exact Toffoli decomposition, with clean work for a ladder-style diffusion.
    q = p.addr_bits
    diffusion_cx = 1 + 12*(q-2) if q >= 2 else 0
    costs = {str(key): dict(uses=oracle.calls[key], **stats)
             for key, (_,stats) in oracle.cache.items()}
    report = dict(previous=x, current=y, encoding=spec.name, seed=seed, factor=factor,
                  addresses=p.size, index_qubits=q, edges=len(edges), valid=int(supported.sum()),
                  sources=len(p.left)-1, score_bits=p.score_bits,
                  budget=budget, phases=phases, checks=checks, queries=phases+checks,
                  selected=details(chosen), quantized_optimum=details(quantized),
                  original_optimum=details(original), search_matches_quantized=(chosen == quantized),
                  clean_score=clean.stats(), phase_oracles=costs, phase_totals=dict(oracle.totals),
                  diffusion_cx_equivalent=phases*diffusion_cx,
                  combined_cx_equivalent=oracle.totals['cx_equivalent'] + phases*diffusion_cx)
    return report, trace


def export(circuit, stem):
    """OpenQASM 2 plus the exact little-endian register allocation."""
    from qiskit import qasm2
    qasm2.dump(circuit.as_qiskit(), str(stem) + '.qasm')
    Path(str(stem) + '.wires.json').write_text(json.dumps(
        dict(registers=circuit.registers, sections=circuit.sections,
             stats=circuit.stats()), indent=2) + '\n')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--case', choices=CASES, default='week_02')
    ap.add_argument('--pair', type=int, nargs=2, default=[58,60], metavar=('PREVIOUS','CURRENT'))
    ap.add_argument('--mode', choices=['log','product'], default='log')
    ap.add_argument('--frac', type=int)
    ap.add_argument('--guard', type=int)
    ap.add_argument('--factor', type=int, default=16)
    ap.add_argument('--seed', type=int, default=20261217)
    ap.add_argument('--out', type=Path, default=Path('output'))
    ap.add_argument('--score-qasm', action='store_true', help='export the clean score XOR circuit')
    ap.add_argument('--qasm', type=int, help='also export a phase oracle at this incumbent address')
    args=ap.parse_args()
    if args.seed < 0 or args.factor < 1 or min(args.pair) < 0:
        ap.error('Use nonnegative seed and readings, positive factor')
    frac = args.frac if args.frac is not None else (16 if args.mode == 'log' else 32)
    guard = args.guard if args.guard is not None else (8 if args.mode == 'log' else 0)
    spec = Spec(args.mode, frac, guard)
    model, n = load(args.case)
    x,y = args.pair
    report, trace = simulate(model,n,x,y,spec,args.seed,args.factor)
    report['case'] = args.case
    stem = f'{args.case}_{x}_{y}_{spec.name}'
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/(stem+'.json')).write_text(json.dumps(report,indent=2)+'\n')
    with (args.out/(stem+'.csv')).open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['queries','iterations','measured','incumbent'])
        writer.writerows(trace)
    if args.qasm is not None or args.score_qasm:
        problem = prepare(model,n,x,y,spec)
        if args.qasm is not None:
            export(compile_oracle(problem,args.qasm), args.out/(stem+f'_phase_{args.qasm}'))
        if args.score_qasm:
            export(compile_oracle(problem), args.out/(stem+'_score'))
    print(stem, 'addresses', report['addresses'], 'positive', report['valid'])
    print('Selected',report['selected'])
    print('Reference',report['original_optimum'])
    print('Phase calls',report['phases'],'measured checks',report['checks'])
    print('Oracle + diffusion CX equivalent',report['combined_cx_equivalent'])


if __name__ == '__main__':
    main()
