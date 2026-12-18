"""Independent estimates near the first two possible mean crossings."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from boundary import SEED, cap, draws, save, upper, use_search


def refine(n):
    costs = []
    errors = 0
    for seed in (SEED,SEED+1):
        rng = np.random.default_rng([seed,6,1,n])
        for _ in range(16):
            r,ph,ck = draws(np.array([n]),16384,rng,(16,))
            costs.append(ph.ravel()+ck.ravel())
            errors += int(np.count_nonzero(r))
    costs = np.concatenate(costs)
    return dict(n=n,trials=len(costs),queries=float(costs.mean()),
                mean_se=float(costs.std(ddof=1)/np.sqrt(len(costs))),
                cap=cap(n),switch=int(use_search(n)),misses=errors,
                error_upper95=upper(errors,len(costs)))


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--jobs',type=int,default=1)
    ap.add_argument('--out',type=Path,default=Path('output'))
    args = ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        data = list(pool.map(refine,(250,251,252,256,257,355,356,365)))
    save(args.out/'refine.csv',data)
