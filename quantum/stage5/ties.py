"""Diagnose disagreements by reconstructing the empirical factor fractions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from fractions import Fraction
from pathlib import Path

import numpy as np

from streams import CASES, stream
from trellis import Decoder, exact
from experiment import save


def empirical(d, observations, w, path):
    n = CASES[d.case]['training_rows']
    states = w.states(d.model,path)
    ids, prob = d.model.left[observations[0]]
    state = w.start[path[0]]
    first = float(prob[np.flatnonzero(ids==state)[0]])
    joint = Fraction(round(first*n),n)
    for t,s in enumerate(w.layers):
        group = path[t+1]
        begin = s.first[group]
        where = np.flatnonzero(s.src[begin:begin+s.count[group]]==path[t])
        if len(where)!=1:
            raise ArithmeticError('Missing or duplicate edge')
        i = s.edge[begin+where[0]]
        e = d.model.edges[observations[t+1]]
        for term in (e.transition[i],e.emission[i]):
            joint *= Fraction(float(term)).limit_denominator(n)
    return states,joint


def check(row):
    case = row['case']
    length = int(row.get('length',2))
    original = 'strict' in row
    basis = 'original product' if original else 'float log'
    d = Decoder(case)
    data = stream(case)
    found = []
    seen = {}
    for start in range(0,len(data)-length+1,length-1):
        obs = data[start:start+length]
        if obs not in seen:
            seen[obs] = None
            w = d.build(obs)
            if w is None:
                continue
            pred = exact(w)[0]
            if original:
                edge, values = d.model.score(*obs)
                layer = w.layers[0]
                i = int(np.flatnonzero(layer.edge==values.argmax())[0])
                ref = [int(layer.src[i]),int(np.searchsorted(layer.first,i,side='right')-1)]
                if layer.dst[ref[1]] == layer.dst[pred[1]]:
                    continue
            else:
                ref = exact(w,True)[0]
            if pred != ref:
                a, pa = empirical(d,obs,w,pred)
                b, pb = empirical(d,obs,w,ref)
                seen[obs] = dict(case=case,length=length,reference=basis,
                                 integer_path=a,other_path=b,ratio=str(pa/pb),same_fraction=pa==pb)
        if seen[obs]:
            found.append(dict(start=start,**seen[obs]))
    if len(found)!=int(row['strict'] if original else row['path_differences']):
        raise ArithmeticError('Disagreement tally changed')
    return found


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('output'))
    ap.add_argument('--jobs',type=int,default=1)
    args = ap.parse_args()
    jobs = []
    for filename,field in [('census.csv','path_differences'),('pairs.csv','strict')]:
        with (args.out/filename).open() as f:
            jobs.extend(r for r in csv.DictReader(f) if int(r[field]))
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = [row for group in pool.map(check,jobs) for row in group]
    save(args.out/'ties.csv',rows)
    print(len(rows),'differences,',sum(r['same_fraction'] for r in rows),'reconstructed ties')
