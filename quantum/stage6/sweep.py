"""Calibrate query cost and failure near padding boundaries."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from boundary import FACTORS, SEED, cap, draws, intervals, padded_size, save, upper, use_search


def sizes():
    grid = {2,3,4,5,8,10,15,19,37,56,60,64,80,96,118,120,128,192,224,240,320,352,384,448,768}
    for b in range(4,17):
        grid.update([2**b-1,2**b,2**b+1])
    for f in FACTORS:
        for first,_ in intervals(f):
            grid.update(range(first-2,first+2))
    for n in (256,365,512):
        grid.update(range(n-12,n+3))
    return sorted(grid)


def measure(task):
    n,trials = task
    totals = [[] for _ in FACTORS]
    for seed in (SEED,SEED+1):
        rng = np.random.default_rng([seed,6,n])
        rank,ph,ck = draws(np.array([n]),trials,rng,FACTORS)
        for i in range(len(FACTORS)):
            totals[i].append((rank[i,0],ph[i,0],ck[i,0]))
    rows = []
    for factor,blocks in zip(FACTORS,totals,strict=True):
        rank,ph,ck = [np.concatenate(a) for a in zip(*blocks)]
        cost = ph+ck
        errors = int(np.count_nonzero(rank))
        bound = upper(errors,len(rank))
        rows.append(dict(n=n,width=padded_size(n),factor=factor,budget=cap(n,factor),
                         switched=int(use_search(n,factor)),trials=len(rank),misses=errors,
                         fallback=int((rank<0).sum()),error_upper95=bound,
                         mean_phases=float(ph.mean()),mean_checks=float(ck.mean()),
                         queries=float(cost.mean()),query_ratio=float(cost.mean()/n),
                         max_queries=int(cost.max()),mean_se=float(cost.std(ddof=1)/np.sqrt(len(rank))),
                         reliable_saving=int(use_search(n,factor) and bound<=0.001)))
    return rows


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--jobs',type=int,default=1)
    ap.add_argument('--trials',type=int,default=16384,help='per seed and size')
    ap.add_argument('--out',type=Path,default=Path('output'))
    args = ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        data = list(pool.map(measure,[(n,args.trials) for n in reversed(sizes())]))
    save(args.out/'sweep.csv',[row for block in reversed(data) for row in block])
    print(len(data),'widths,',len(data)*args.trials*2,'trajectories')
