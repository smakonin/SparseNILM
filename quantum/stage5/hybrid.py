"""Independent replay of the 16x hybrid, including reversible lookup cost."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import math

import numpy as np

from streams import CASES, LENGTHS, stream
from trellis import Decoder, compiler, exact, final_candidates, problem
from experiment import SEED, save
from gates import execute
from qsv import search
from replay_frontier import Meter, phase_costs
from run import phase_stats, verify_score
from simulate import locations

TRIALS = 128


def check(case):
    d = Decoder(case)
    data = stream(case)
    rows = []
    for length in LENGTHS[1:]:
        for offset in locations(data,length):
            w = d.build(data[offset:offset+length])
            if w is None:
                continue
            if any(layer.count.max()>=256 for layer in w.layers[:-1]):
                raise ValueError('Rerun with full switching at interior states')
            last = w.layers[-1]
            prefix = exact(w)[2]
            p = problem(prefix[last.src],last.b)
            budget = math.ceil(16*math.sqrt(p.size))
            active = len(last.src)>budget+1
            record = dict(case=case,length=length,offset=offset,edges=w.work,
                          terminal=len(last.src),retained=len(final_candidates(w,prefix)),
                          switched=int(active),budget=budget)
            reads = qubits = 0
            if active:
                make = compiler('packed')
                _, words, valid = verify_score(p,make)
                reads, cost = phase_costs(p)
                c = make(p,0)
                np.testing.assert_array_equal(execute(c),p.better_mask(0))
                stats = phase_stats(c)
                qubits = c.n
                if stats['cx_equivalent'] != cost[0] or stats['rom_cx_equivalent'] != reads:
                    raise ArithmeticError('Incorrect gate charge')
                scores = np.where(valid,(1<<p.score_bits)-words,0)[None,:]
            for seed in (SEED,SEED+1):
                phases = checks = misses = total = 0
                cpu = w.work
                if active:
                    rng = np.random.default_rng([seed,5,int(case[-2:]),int(case.startswith('week')),
                                                 length,offset])
                    oracle = Meter(scores,cost[None,:])
                    snap, = search(oracle,TRIALS,[budget],rng)
                    invalid = snap.address >= len(last.src)
                    misses = int((np.where(invalid,0,snap.address) != scores.argmax()).sum())
                    phases = int(snap.phases.sum())
                    checks = int(snap.checks.sum()+invalid.sum())
                    total = int(oracle.total[0])
                    cpu -= len(last.src)
                rows.append(dict(**record,seed=seed,trials=TRIALS,misses=misses,phases=phases,
                                 checks=checks,query_proxy=cpu*TRIALS+checks+phases,
                                 qubits=qubits,cx=total,read_cx=phases*reads))
    print(case,'done',flush=True)
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('output'))
    ap.add_argument('--jobs',type=int,default=1)
    args = ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = [r for part in pool.map(check,CASES) for r in part]
    save(args.out/'hybrid.csv',rows)
