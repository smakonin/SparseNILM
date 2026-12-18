"""Stage 2 trajectory simulation with Stage 3 integer scores, without gate expansion."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path

import numpy as np

from encoding import CASES, Spec, prepare
from experiment import BLOCK, FACTORS, SEED, TRIALS, read_case, save
from qsv import AnalyticOracle, padded_size, search


def replay(task):
    case, seed = task
    model, pairs, ref, _ = read_case(case)
    n = CASES[case]['training_rows']
    bands = defaultdict(list)
    for i, (_,y,_) in enumerate(pairs):
        bands[padded_size(len(model.edges[y]))].append(i)
    rows = [Counter() for _ in FACTORS]
    for width, indices in sorted(bands.items()):
        limits = [math.ceil(f * math.sqrt(width)) for f in FACTORS]
        for offset in range(0, len(indices), BLOCK):
            ix = indices[offset:offset+BLOCK]
            rng = np.random.default_rng([seed, int(case[-2:]), int(case.startswith('week')),
                                         width, offset])
            table = np.zeros((len(ix),width))
            scores = np.zeros_like(table)
            dest = np.full(table.shape, -1, np.int64)
            for k,i in enumerate(ix):
                x,y,f = pairs[i]
                problem = prepare(model,n,x,y,Spec())
                words,valid = problem.reference()
                # Exact monotone recoding of integer costs for the higher-is-better API.
                table[k] = np.where(valid,(1 << problem.score_bits)-words,0)
                e,w = model.score(x,y)
                scores[k,:len(w)] = w
                dest[k,:len(w)] = e.destination
            outputs = search(AnalyticOracle(table), TRIALS, limits, rng)
            batch = np.arange(len(ix))[:,None]
            target_id = np.array([ref[i]['k'] for i in ix])[:,None]
            peak = np.array([ref[i]['best'] for i in ix])[:,None]
            support = peak > 0
            freq = np.array([pairs[i][2] for i in ix])[:,None]
            fixed_best = table.argmax(axis=1)[:,None]
            for counts, snap in zip(rows, outputs):
                score = scores[batch,snap.address]
                if np.any((score > 0) & ~support):
                    raise AssertionError('Unsupported positive')
                correct = (dest[batch,snap.address] == target_id) & (score == peak)
                for name, mask in [('strict',correct),('state',dest[batch,snap.address]==target_id),
                                   ('integer_optimum',snap.address == fixed_best)]:
                    failures = (~mask) & support
                    counts[name+'_misses'] += int(failures.sum())
                    counts[name+'_weighted_misses'] += int((failures * freq).sum())
                counts['supported_trials'] += int(support.sum())*TRIALS
                counts['weighted_trials'] += int((freq*support).sum())*TRIALS
                counts['unsupported_trials'] += int((~support).sum())*TRIALS
                counts['phase_calls_weighted'] += int((freq*snap.phases).sum())
    print(case,seed,'done',flush=True)
    return [dict(case=case,seed=seed,factor=f,**counts,
                 weighted_strict=1-counts['strict_weighted_misses']/counts['weighted_trials'])
            for f,counts in zip(FACTORS,rows)]


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--jobs',type=int,default=1)
    ap.add_argument('--out',type=Path,default=Path('replay.csv'))
    args=ap.parse_args()
    with ProcessPoolExecutor(args.jobs) as workers:
        cases=workers.map(replay,[(c,s) for s in (SEED,SEED+1) for c in CASES])
        save(args.out,[row for block in cases for row in block])
