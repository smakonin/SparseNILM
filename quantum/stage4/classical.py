"""Time classical work separately from the circuit resource estimates."""
import argparse
import csv
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from access import (CASES, ROOT, Column, FrontierIndex, compiler, load, load_left,
                    reduce_ids, subset)
from experiment import save


def time_us(fn, pairs, repetitions):
    timings = []
    for _ in range(repetitions):
        start = perf_counter_ns()
        for x,y in pairs:
            fn(x,y)
        timings.append((perf_counter_ns() - start) / len(pairs) / 1000)
    return median(timings)


def time_case(case, repetitions):
    m,n = load(case)
    with (ROOT / 'inputs' / (case.split('_')[0]+'.csv')).open() as f:
        pairs = [(int(x),int(y)) for x,y,_ in (row.values() for row in csv.DictReader(f))]
    start = perf_counter_ns()
    index = {y: Column.build(m,y,n) for y in {y for x,y in pairs}}
    build_ms = (perf_counter_ns()-start)/1e6
    memory = sum(v.nbytes for col in index.values() for v in vars(col).values())
    start = perf_counter_ns()
    fast = FrontierIndex(m, n, index.keys())
    fast_ms = (perf_counter_ns()-start)/1e6
    costs = np.zeros(len(m.states), np.int64)
    present = np.zeros(len(m.states), bool)
    make = compiler('frontier')

    def scan(x,y):
        _,w = m.score(x,y)
        if len(w):
            k = int(w.argmax())
            if w[k] > 0:
                return k
        return None

    def bind(x,y):
        load_left(m, x, n, costs, present)
        return index[y].bind(costs, present)

    def integer(x,y):
        p = bind(x,y)
        ids = np.flatnonzero(p.present[p.source])
        if len(ids):
            value = (p.left[p.source[ids]] + p.right[ids]) >> p.spec.guard
            return int(ids[value.argmin()])
        return None

    def shortlist(x,y):
        p = bind(x,y)
        return p, reduce_ids(p, 'frontier', index[y].by_source)

    def filtered(x,y):
        p, ids = shortlist(x,y)
        if len(ids):
            value = (p.left[p.source[ids]] + p.right[ids]) >> p.spec.guard
            return int(ids[value.argmin()])
        return None

    def first_circuit(x,y):
        p, ids = shortlist(x,y)
        if len(ids) > 1:
            return make(subset(p, ids), 0)
        return None

    def fast_circuit(x,y):
        ids, p = fast.problem(x,y)
        if len(ids) > 1:
            return make(p, 0)
        return None

    start = perf_counter_ns()
    cached = {(x,y): scan(x,y) for x,y in pairs}
    populate_ms = (perf_counter_ns()-start)/1e6
    for x,y in pairs:
        if not np.array_equal(shortlist(x,y)[1], fast.candidates(x,y)):
            raise ArithmeticError('Indexed filter changed the candidates')
        if not integer(x,y) == filtered(x,y) == fast.scan(x,y):
            raise ArithmeticError('Filter changed the integer optimum')
    row = dict(case=case, distinct=len(pairs), repetitions=repetitions,
               index_ms=build_ms, extra_array_bytes=memory, cache_build_ms=populate_ms,
               fast_index_ms=fast_ms, fast_array_bytes=fast.extra_bytes)
    for key, fn in [('float_scan',scan), ('cached',lambda x,y: cached[x,y]),
                    ('integer_scan',integer), ('filter_only',shortlist),
                    ('filter_scan',filtered), ('filter_first_compile',first_circuit),
                    ('indexed_filter',fast.candidates), ('indexed_scan',fast.scan),
                    ('indexed_first_compile',fast_circuit)]:
        row[key+'_us'] = time_us(fn, pairs, repetitions)
    print(case, 'float scan', round(row['float_scan_us'],2), 'filter and scan',
          round(row['filter_scan_us'],2), 'us', flush=True)
    return row


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=Path('output'))
    ap.add_argument('--repetitions', type=int, default=3)
    args = ap.parse_args()
    if args.repetitions < 1:
        ap.error('Use at least one repetition')
    args.out.mkdir(parents=True, exist_ok=True)
    save(args.out / 'classical.csv', [time_case(c,args.repetitions) for c in CASES])
