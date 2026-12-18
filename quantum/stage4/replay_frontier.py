"""Analytic replay with exact CX accounting for the filtered log circuit."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path

import numpy as np

from access import CASES, Column, compiler, load_left, reduce_ids, subset
from experiment import BLOCK, SEED, TRIALS, read_case, save
from qsv import AnalyticOracle, search


def phase_costs(p):
    """One exact cost per possible incumbent, including the reverse circuit."""
    c = compiler('frontier')(p, 0)
    reads = 2*sum(6 if op[0] == 'ccx' else int(op[0] == 'cx')
                  for op in c.ops[:c.sections['edge_read']])
    # Per bit, the add and its inverse use four CCX and eight CX.
    base = reads + 32*p.work_bits
    costs = np.full(p.size, base, np.int64)
    for i in range(len(p.source)):
        word, valid = p.at(i)
        key = (word << p.addr_bits) | i
        if valid and key:
            low = (key & -key).bit_length()-1
            # Borrow and inverse have two CX, two CCX per further bit and one CZ.
            costs[i] += 3 + 12*(p.addr_bits+p.score_bits-low-1)
    return reads, costs


class Meter(AnalyticOracle):
    def __init__(self, scores, phase):
        super().__init__(scores)
        self.phase = phase
        self.total = np.zeros(self.size, np.int64)
        self.diffusion = 1+12*(self.width.bit_length()-3) if self.width >= 4 else 0

    def sample(self, row, incumbent, steps, rng):
        # search() can skip trajectories that exceed the next budget.
        # Count each completed call, retaining per-row totals across checkpoints.
        np.add.at(self.total, row, steps*(self.phase[row, incumbent]+self.diffusion))
        return super().sample(row, incumbent, steps, rng)


def replay(case):
    model, pairs, ref, _ = read_case(case)
    n = CASES[case]['training_rows']
    columns = {y: Column.build(model, y, n) for y in {y for _,y,_ in pairs}}
    costs = np.zeros(len(model.states), np.int64)
    present = np.zeros(len(model.states), bool)
    groups = defaultdict(list)
    for i, (x,y,f) in enumerate(pairs):
        load_left(model, x, n, costs, present)
        col = columns[y]
        base = col.bind(costs, present)
        ids = reduce_ids(base, 'frontier', col.by_source)
        if not len(ids):
            continue
        p = subset(base, ids)
        read, gates = phase_costs(p)
        words, valid = p.reference()
        scores = np.where(valid, (1 << p.score_bits) - words, 0)
        edges, reference = model.score(x,y)
        good = np.zeros(p.size, bool)
        good[:len(ids)] = ((reference[ids] == ref[i]['best']) &
                           (edges.destination[ids] == ref[i]['k']))
        groups[p.size].append((f, scores, read, gates, good, len(ids)))
    rows = []
    for seed in (SEED, SEED+1):
        for factor in (8, 16, 32):
            counts = Counter({f'misses_d{w}': 0 for w in (1, 2, 4, 8, 16, 32)})
            for size, data in sorted(groups.items()):
                limit = math.ceil(factor*math.sqrt(size))
                for start in range(0, len(data), BLOCK):
                    batch = data[start:start+BLOCK]
                    freq, scores, read, gates, good, candidates = map(np.asarray, zip(*batch))
                    rng = np.random.default_rng([seed, int(case[-2:]), int(case.startswith('week')),
                                                 size, start])
                    oracle = Meter(scores, gates)
                    # Use the same sequence of checkpoints for coupled trajectories.
                    limits = [math.ceil(f*math.sqrt(size)) for f in (8,16,32) if f <= factor]
                    snap = search(oracle, TRIALS, limits, rng)[-1]
                    misses = snap.address != scores.argmax(axis=1)[:,None]
                    diff = ~good[np.arange(len(batch))[:,None], snap.address]
                    counts['trials'] += len(batch)*TRIALS
                    counts['integer_misses'] += int(misses.sum())
                    counts[f'misses_d{size}'] += int(misses.sum())
                    if size == 2:
                        counts['two_reads'] += int((freq*read) @ snap.phases.sum(axis=1))
                        counts['two_total'] += int(freq @ oracle.total)
                        counts['two_checks'] += int(freq @ snap.checks.sum(axis=1))
                        counts['two_trials'] += int(freq.sum())*TRIALS
                    counts['reference_differences'] += int(diff.sum())
                    counts['weighted_trials'] += int(freq.sum())*TRIALS
                    counts['weighted_integer_misses'] += int((misses*freq[:,None]).sum())
                    counts['weighted_differences'] += int((diff*freq[:,None]).sum())
                    counts['weighted_checks'] += int(freq @ snap.checks.sum(axis=1))
                    counts['weighted_phases'] += int(freq @ snap.phases.sum(axis=1))
                    counts['weighted_scan'] += int(freq @ candidates)*TRIALS
                    counts['weighted_reads'] += int((freq*read) @ snap.phases.sum(axis=1))
                    counts['weighted_total'] += int(freq @ oracle.total)
            rows.append(dict(case=case, seed=seed, factor=factor, **counts))
    print(case, 'done', flush=True)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('output'))
    parser.add_argument('--jobs', type=int, default=1)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        results = [row for batch in pool.map(replay, CASES) for row in batch]
    save(args.out / 'replay.csv', results)
