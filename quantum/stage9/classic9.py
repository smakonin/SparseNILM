"""Classical controls on identical support and streaming order."""
import argparse
import csv
from pathlib import Path
from time import perf_counter_ns
from statistics import median
import numpy as np

from oracle9 import CASES, compress, candidates, save, stream
from codec8 import INPUT
from forward9 import rows_for
from qsv import SparseModel


def benchmark(a,b):
    """Direct recurrent lookup by occurrence and lazy exact memoization."""
    def scan():
        result = []
        for key in a:
            x,y,d = b[key]
            result.append(int(d[(x+y).argmin()]) if len(x) else 0)
        return result

    def cached():
        seen = {}
        result = []
        for key in a:
            if key not in seen:
                x,y,d = b[key]
                seen[key] = int(d[(x+y).argmin()]) if len(x) else 0
            result.append(seen[key])
        return result

    def duration(fn):
        times = []
        for i in range(5):
            t = perf_counter_ns()
            result = fn()
            times.append((perf_counter_ns()-t)/1e6)
        return median(times),result

    direct,one = duration(scan)
    cache,two = duration(cached)
    if one!=two:
        raise ArithmeticError('Cache changed predictions')
    return direct,cache


def case(label,path,values):
    model = SparseModel(path)
    pairs = list(zip(values,values[1:]))
    groups = {}
    gaps = []
    work = checked = 0
    for key in dict.fromkeys(pairs):
        inputs = rows_for(model,*key)
        if inputs is None:
            groups[key] = (np.empty(0,np.int64),)*3
            continue
        a,b,d,v = inputs
        x,y = compress(a,21),compress(b,21)
        win,ref = int((x+y).argmin()),int(v.argmax())
        if d[win]!=d[ref]:
            gaps.append(dict(case=label,previous=key[0],current=key[1],freq=pairs.count(key),
                float_state=d[ref],int_state=d[win],float_gap_ulps=(v[ref]-v[win])/np.spacing(v[ref]),
                integer_gap=int((x[ref]+y[ref])-(x[win]+y[win]))))
        groups[key] = x,y,d
        # A classical two-bit screen may cheaply reject a candidate by
        # comparing its lower bound with a running incumbent. Stable order.
        coarse = (x>>19)+(y>>19)
        prior = np.minimum.accumulate(x+y)
        checked += 1+int((coarse[1:]<=(prior[:-1]>>19)).sum())
        work += len(x)
    direct,cached = benchmark(pairs,groups)
    return dict(case=label,loads=len(model.labels),pairs=len(pairs),keys=len(groups),
                scan_scores=sum(len(groups[k][0]) for k in pairs),cached_scores=work,
                cached_bound_checks=work,remaining_full_checks=checked,
                scan_ms=direct,cached_ms=cached),gaps


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('output'))
    out = ap.parse_args().out
    results = [case(c,INPUT/(c+'.json.gz'),stream(c)) for c in sorted(CASES)]
    with (out/'forward_manifest.csv').open() as file:
        for r in csv.DictReader(file):
            data = np.load(out/('test'+r['block']+'.npy'),allow_pickle=False)
            results.append(case('block'+r['block']+'_'+r['loads'],out/r['file'],data[:,0].tolist()))
    save(out/'classical.csv',[r for r,_ in results])
    save(out/'integer_gaps.csv',[g for _,gaps in results for g in gaps])
