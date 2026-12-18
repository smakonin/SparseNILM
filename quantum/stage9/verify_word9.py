"""Directly check a near-threshold budget in the stored-sum sensitivity.

Use only positive time-domain probabilities on every R1Hz list. The
threshold is so close that two transform settings can differ by one
unit of budget on a held comparison. No transform enters this program.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path

from precomputed9 import SIZES, prepare
from large_tables9 import save
from large_robustness9 import all_budgets
from verify_large9 import real_law

PAIRS = [(911, 1288), (911, 1289), (912, 1289),
         (912, 1290), (913, 1290), (913, 1291)]
REFERENCE = (453, 640)
FIELDS = ('address', 'joint', 'cx', 'reads', 'mass')


def compute(task):
    d, panel = task
    i = SIZES.index(d)
    bs = sorted({x[i] for x in PAIRS})
    target = real_law(panel, 'fixed21', [REFERENCE[i]])
    trial = real_law(panel, 'hold4', bs)
    return [{k: float(target[k][0]) for k in FIELDS}] + [
        {k: float(trial[k][bs.index(x[i])]) for k in FIELDS} for x in PAIRS]


def recalculate(evidence, jobs):
    _, idx = all_budgets(SIZES)
    vectors = list(zip(*(idx[d]+1 for d in SIZES)))
    at = vectors.index(PAIRS[0])
    if vectors[at:at+len(PAIRS)] != PAIRS:
        raise ArithmeticError('Missing or intervening vector')
    inputs, _ = prepare(evidence, 'r1hz')
    tasks = [(d, row) for d in SIZES for row in inputs[d]]
    records = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for j, record in enumerate(pool.map(compute, tasks), 1):
            records.append(record)
            if j % 20 == 0 or j == len(tasks):
                print(j, 'of', len(tasks), 'lists', flush=True)
    totals = []
    for j, (b, c) in enumerate([REFERENCE]+PAIRS):
        row = {k: math.fsum(r[j][k] for r in records) for k in FIELDS}
        if abs(row['mass']-3534) > 1e-8:
            raise ArithmeticError('Loss of mass')
        limit = totals[0] if j else row
        totals.append(dict(group='r1hz', lists=len(tasks), calls=3534,
                           policy='hold4' if j else 'fixed21', d512=b, d1024=c,
                           **row, ratio=max(row[k]/limit[k] for k in ('address', 'joint'))))
    return totals


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evidence', type=Path, default=Path('evidence'))
    p.add_argument('--out', type=Path, default=Path('output/large/report/one_word_time.csv'))
    p.add_argument('--jobs', type=int, default=4)
    args = p.parse_args()
    rows = recalculate(args.evidence, args.jobs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save(args.out, rows)
    for row in rows:
        print(row['d512'], row['d1024'], row['ratio'])
