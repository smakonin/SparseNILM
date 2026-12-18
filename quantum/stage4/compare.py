"""Execute and compare reversible access circuits on SparseNILM models."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path

import numpy as np

from access import CASES, FIXED, METHODS, FrontierIndex, compiler, load, optimum, prepare, reduce_ids, subset
from experiment import PRIMARY, SEED, save
from gates import execute
from qsv import search
from run import CircuitOracle, export, phase_stats, verify_score


def measure(case, x, y, methods, full=False, seed=SEED, factor=PRIMARY, out=None, qasm=False):
    model, n = load(case)
    base = prepare(model, n, x, y)
    target = optimum(base)
    records = []
    original_trace = None
    for name in methods:
        if name == 'frontier' and x in model.left and y in model.edges:
            index = FrontierIndex(model, n, [y])
            ids, p = index.problem(x, y)
            np.testing.assert_array_equal(ids, reduce_ids(base, name))
        else:
            ids = reduce_ids(base, name)
            p = subset(base, ids)
        make = compiler(name)
        score, words, valid = verify_score(p, make)
        live = np.flatnonzero(valid)
        best = int(live[words[live].argmin()]) if len(live) else None
        if (None if best is None else int(ids[best])) != target:
            raise ArithmeticError('Reduction changed the optimum')
        old = int(live[0]) if len(live) else 0
        phase = make(p, old)
        signs = execute(phase)
        np.testing.assert_array_equal(signs, p.better_mask(old))
        stats = phase_stats(phase)
        row = dict(case=case, previous=x, current=y, method=name,
                   edges=len(ids), addresses=p.size, positive=len(live), index_bits=p.addr_bits,
                   optimum=target, threshold=old, marked=int(signs.sum()),
                   score_qubits=score.n, score_cx=score.stats()['cx_equivalent'], **stats)
        stem = f'{case}_{x}_{y}_{name}'
        if qasm:
            export(score, out / (stem+'_score'))
            export(phase, out / (stem+f'_phase_{old}'))
            info = dict(case=case, previous=x, current=y, method=name, threshold=old,
                        original_edge_ids=ids.tolist(), addresses=p.size,
                        encoding=p.spec.name, padding_begins=len(ids))
            (out / (stem+'_mapping.json')).write_text(json.dumps(info, indent=2)+'\n')
        del score, phase
        if full:
            oracle = CircuitOracle(p, make)
            trace = []
            budget = math.ceil(factor*math.sqrt(p.size))
            result, = search(oracle, 1, [budget], np.random.default_rng(seed), trace)
            measured = int(result.address[0, 0])
            chosen = int(ids[measured]) if valid[measured] else None
            state = model.address(y, chosen)[1] if chosen is not None else None
            if name in FIXED:
                if original_trace is not None and trace != original_trace:
                    raise ArithmeticError('Fixed-address trace mismatch')
                original_trace = trace
            phases = int(result.phases[0, 0])
            if phases != sum(oracle.calls.values()):
                raise ArithmeticError('Incomplete phase accounting')
            diff = phases * (1+12*(p.addr_bits-2) if p.addr_bits >= 2 else 0)
            total = oracle.totals['cx_equivalent'] + diff
            reads = oracle.totals['rom_cx_equivalent']
            row.update(seed=seed, factor=factor, budget=budget, selected=chosen,
                       destination=state, success=chosen == target, phases=phases, checks=len(trace),
                       read_total=reads, diffusion=diff, total_cx=total,
                       read_fraction=reads / total if total else None)
            if out:
                save(out / (stem+'_trace.csv'), [
                    dict(queries=k, iterations=j, measured=a, incumbent=b,
                         original_incumbent=int(ids[b]) if valid[b] else None)
                    for k,j,a,b in trace])
            print(name, 'selected', chosen, 'of', len(ids), 'candidates, CX equivalents', total,
                  flush=True)
        records.append(row)
    return records


def sweep_item(args):
    return measure(*args, METHODS)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=CASES, default='week_02')
    parser.add_argument('--pair', type=int, nargs=2, default=[58,60])
    parser.add_argument('--methods', choices=METHODS, nargs='+', default=METHODS)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--factor', type=int, default=PRIMARY)
    parser.add_argument('--out', type=Path, default=Path('output'))
    parser.add_argument('--qasm', action='store_true', help='Export both oracles and address map')
    parser.add_argument('--sweep', action='store_true', help='Check score and phase for 14 inputs')
    parser.add_argument('--jobs', type=int, default=1)
    args = parser.parse_args()
    if args.jobs < 1 or min(args.pair) < 0 or args.factor < 1 or args.seed < 0:
        parser.error('Invalid readings, job count, seed or budget')
    args.out.mkdir(parents=True, exist_ok=True)
    if args.sweep:
        if args.qasm:
            parser.error('Use a single input for QASM export')
        tasks = [(c,58,60) for c in CASES] + [('paper_15',133,147), ('paper_19',607,607),
                                             ('week_19',519,152), ('week_02',530,574)]
        with ProcessPoolExecutor(args.jobs) as pool:
            rows = [r for batch in pool.map(sweep_item, tasks) for r in batch]
        save(args.out / 'resources.csv', rows)
        print('Checked', len(rows), 'score and phase pairs over',
              sum(r['addresses'] for r in rows), 'addresses per type')
    else:
        x,y = args.pair
        rows = measure(args.case, x, y, args.methods, True, args.seed, args.factor,
                       args.out, args.qasm)
        save(args.out / f'{args.case}_{x}_{y}_search.csv', rows)
