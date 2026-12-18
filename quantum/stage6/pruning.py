"""Stage 4 dominance checks applied separately at each interior destination."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from boundary import SEED, save
from synthetic import Balanced, SCENARIOS


def survivors(left,right):
    order = np.lexsort((right,left),axis=1)
    b = np.take_along_axis(right,order,axis=1)
    keep = b == np.minimum.accumulate(b,axis=1)
    mask = np.empty_like(keep)
    np.put_along_axis(mask,order,keep,axis=1)
    return mask


def check(task):
    (size,degree,bins),seed = task
    model = Balanced(size,degree,bins,seed)
    prefix = model.initial
    counts = []
    for step in range(len(model.obs)-2):
        src,right = model.layer(step)
        left = prefix[src]
        keep = survivors(left,right)
        score = left+right
        prefix = score.min(axis=1)
        if np.any((score==prefix[:,None]) & ~keep):
            raise ArithmeticError('Removed an optimum')
        counts.append(keep.sum(axis=1))
    n = np.concatenate(counts)
    return dict(states=size,degree=degree,bins=bins,seed=seed,live=model.live,
                destinations=model.m,groups=len(n),edges=len(n)*model.live,
                retained=int(n.sum()),maximum=int(n.max()),singletons=int((n==1).sum()))


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('output'))
    ap.add_argument('--jobs',type=int,default=1)
    args = ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(check,[(s,t) for s in SCENARIOS for t in (SEED,SEED+1)]))
    save(args.out/'pruning.csv',results)
    print('maximum',max(r['maximum'] for r in results))
