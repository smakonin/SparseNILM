"""Exhaustive preservation of all Stage 3 optima, plus compact circuit checks."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from access import (CASES, REDUCED, Column, FrontierIndex, compiler, load_left, prepare,
                    reduce_ids, subset)
from experiment import read_case, save
from gates import execute
from run import verify_score


def check_case(task):
    case, folder = task
    model, pairs, ref, _ = read_case(case)
    n = CASES[case]['training_rows']
    columns = {y: Column.build(model, y, n) for y in {y for _,y,_ in pairs}}
    fast = FrontierIndex(model, n, columns.keys())
    costs = np.zeros(len(model.states), np.int64)
    present = np.zeros(len(model.states), bool)
    make = compiler('frontier')
    counts = Counter()
    records = []
    for i, (x,y,f) in enumerate(pairs):
        load_left(model, x, n, costs, present)
        col = columns[y]
        base = col.bind(costs, present)
        words, valid = base.reference()
        independent = prepare(model, n, x, y)
        other, ok = independent.reference()
        if not np.array_equal(valid, ok) or not np.array_equal(words, other):
            raise ArithmeticError('Reusable index disagrees with Stage 3')
        hits = np.flatnonzero(valid)
        targets = hits[words[hits] == words[hits].min()] if len(hits) else hits
        if len(hits) != ref[i]['scores']:
            raise ArithmeticError('Incorrect support')
        row = dict(previous=x, current=y, frequency=f, edges=len(base.source),
                   by_source=len(col.by_source), ties=len(targets))
        for method in REDUCED:
            ids = reduce_ids(base, method, col.by_source)
            if len(ids) and (not np.all(ids[1:] > ids[:-1]) or not valid[ids].all()):
                raise ArithmeticError('Ordering or support error')
            if not np.array_equal(ids[words[ids] == words[ids].min()] if len(ids) else ids, targets):
                raise ArithmeticError((case, x, y, method, 'changed optimal set'))
            row[method] = len(ids)
        fast_ids, p = fast.problem(x,y)
        if not np.array_equal(fast_ids, ids) or p.work_bits != subset(base,ids).work_bits:
            raise ArithmeticError('Indexed compiler input changed')
        _, scores, _ = verify_score(p, make)
        if not np.array_equal(scores[:len(ids)], words[ids]):
            raise ArithmeticError('Original word mismatch')
        phase = make(p, 0)
        signs = execute(phase)
        np.testing.assert_array_equal(signs, p.better_mask(0))
        reads = 2*sum(6 if op[0] == 'ccx' else int(op[0] == 'cx')
                      for op in phase.ops[:phase.sections['edge_read']])
        row.update(frontier_addresses=p.size, frontier_qubits=phase.n, read_cx=reads)
        counts['basis_inputs'] += p.size
        if len(targets):
            best = int(targets[0])
            e,w = model.score(x,y)
            mismatch = int(w[best] != ref[i]['best'] or e.destination[best] != ref[i]['k'])
            counts['binary64_differences'] += f*mismatch
            counts['tied_occurrences'] += f*int(len(targets) > 1)
            counts['needs_search' if len(ids)>1 else 'single'] += f
        else:
            counts['unsupported'] += f
        records.append(row)
    save(folder / (case+'_pairs.csv'), records)
    row = dict(case=case, distinct=len(pairs), occurrences=sum(f for _,_,f in pairs))
    for key in ['unsupported','single','needs_search','tied_occurrences','binary64_differences',
                'basis_inputs']:
        row[key] = counts[key]
    for k in ['edges','by_source',*REDUCED,'frontier_addresses','read_cx']:
        row[k+'_weighted'] = sum(r[k]*r['frequency'] for r in records)
    row['max_frontier'] = max(r['frontier'] for r in records)
    row['column_rows'] = sum(len(col.right) for col in columns.values())
    row['index_rows'] = sum(len(col.by_source) for col in columns.values())
    print(case, row['single'], 'single,', row['needs_search'], 'need search', flush=True)
    return row


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=Path('output'))
    ap.add_argument('--jobs', type=int, default=1)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(check_case, [(c, args.out) for c in CASES]))
    save(args.out / 'audit.csv', results)
