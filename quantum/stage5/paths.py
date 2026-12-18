"""Give whole-path search an optimistic oracle and compare with dynamic programming."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path

import numpy as np

from streams import CASES, LENGTHS, stream
from trellis import Decoder, exact, path_count
from simulate import locations
from qsv import AnalyticOracle, search
from experiment import SEED, save

LIMIT = 1 << 19


def enumerate_words(w, limit=LIMIT):
    """List each live path once, in reverse-time Viterbi tie order."""
    if path_count(w) > limit:
        raise ValueError('Path expansion exceeds limit')
    costs = [np.array([x],np.int64) for x in w.initial]
    for layer in w.layers:
        chunks = [costs[i] + b for i,b in zip(layer.src,layer.b,strict=True)]
        costs = [np.concatenate(chunks[i:i+k]) for i,k in zip(layer.first,layer.count,strict=True)]
    return np.concatenate(costs)


def study(case):
    d = Decoder(case)
    data = stream(case)
    rows = []
    for n in LENGTHS[1:]:
        for start in locations(data,n):
            w = d.build(data[start:start+n])
            if w is None:
                continue
            number = path_count(w)
            base = dict(case=case,length=n,start=start,edges=w.work,paths=number)
            if number>LIMIT:
                rows.append(dict(**base,trials=0,misses='',mean_queries='',edge_ratio=''))
                continue
            words = enumerate_words(w)
            target = int(words.argmin())
            if len(words)!=number or int(words[target]) != exact(w)[1]:
                raise ArithmeticError('Enumeration and sparse DP disagree')
            # Fixed positive offset chosen from the input scale, independent of optimum.
            if words.max() >= 1<<50:
                raise OverflowError('Insufficient precision for analytic ranks')
            oracle = AnalyticOracle(((1<<50)-words)[None,:])
            budget = math.ceil(16*math.sqrt(oracle.width))
            failures = queries = 0
            for seed in (SEED,SEED+1):
                rng = np.random.default_rng([seed,int(case[-2:]),int(case.startswith('week')),n,start])
                snap, = search(oracle,128,[budget],rng)
                failures += int((snap.address!=target).sum())
                queries += int(snap.queries.sum())
            rows.append(dict(**base,trials=256,misses=failures,mean_queries=queries/256,
                             edge_ratio=queries*(n-1)/(256*w.work)))
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('output'))
    ap.add_argument('--jobs',type=int,default=1)
    args = ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = [r for group in pool.map(study, CASES) for r in group]
    save(args.out/'paths.csv',rows)
    print(len(rows),'supported windows,',sum(r['trials']>0 for r in rows),'enumerated')
