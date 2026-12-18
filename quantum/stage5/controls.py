"""Classical controls, CPU timing, and pairwise checks against original SparseNILM."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from streams import CASES, LENGTHS, stream
from trellis import Decoder, compiler, exact, final_candidates, problem, trace, winners
from experiment import read_case, save
from simulate import locations


def prefix(window):
    score = window.initial
    parents = []
    for layer in window.layers[:-1]:
        words = score[layer.src]+layer.b
        win = winners(words,layer)
        score = words[win]
        parents.append(layer.src[win])
    return score, parents


def last_min(layer, score, ids=None):
    if ids is None:
        return int((score[layer.src]+layer.b).argmin())
    return int(ids[(score[layer.src[ids]]+layer.b[ids]).argmin()])


def optimized(window):
    score, parents = prefix(window)
    layer = window.layers[-1]
    i = last_min(layer, score)
    j = int(np.searchsorted(layer.first,i,side='right')-1)
    return trace(window,parents,int(layer.src[i])) + [j]


def first_compile(layer, score, ids):
    if len(ids)>1:
        p = problem(score[layer.src[ids]],layer.b[ids])
        return compiler('packed')(p,0)
    return None


def elapsed(fn, repeat=5):
    timings = []
    for _ in range(repeat):
        t = perf_counter_ns()
        fn()
        timings.append((perf_counter_ns()-t)/1000)
    return median(timings)


def times(d, stream_data):
    rows = []
    for n in LENGTHS[1:]:
        for start in locations(stream_data,n):
            obs = stream_data[start:start+n]
            w = d.build(obs)
            if w is None:
                continue
            last = w.layers[-1]
            score,_ = prefix(w)
            ids = final_candidates(w,score)
            ref = exact(w)[0]
            untrimmed = d.build(obs,False)
            if (optimized(w) != ref or last_min(last,score,ids)!=last_min(last,score)
                    or untrimmed.states(d.model,exact(untrimmed)[0])
                    != w.states(d.model,ref)):
                raise ArithmeticError('Untrimmed and trimmed decoding differ')
            all_ids = np.arange(len(last.src))
            rows.append(dict(case=d.case,length=n,offset=start,edges=w.work,terminal=len(last.src),
                      retained=len(ids),build_us=elapsed(lambda:d.build(obs)),
                      scan_path_us=elapsed(lambda:optimized(w)),
                      terminal_min_us=elapsed(lambda:last_min(last,score),11),
                      filter_and_min_us=elapsed(lambda:last_min(last,score,final_candidates(w,score))),
                      first_phase_us=elapsed(lambda:first_compile(last,score,all_ids),3),
                      filtered_phase_us=elapsed(lambda:first_compile(last,score,ids),3)))
    return rows


def pair_control(d):
    # read_case independently rebuilds the reference and checks its original digest.
    _, pairs, reference, _ = read_case(d.case)
    counts = Counter()
    for (x,y,f),ref in zip(pairs,reference,strict=True):
        w = d.build((x,y))
        if (w is None)!=(ref['scores']==0):
            raise ArithmeticError('Pair support mismatch')
        if w is None:
            counts['unsupported'] += f
            continue
        path = exact(w)[0]
        layer = w.layers[0]
        i = int((w.initial[layer.src]+layer.b).argmin())
        j = layer.edge[i]
        edge,prob = d.model.score(x,y)
        if (float(prob.max()),int(edge.destination[prob.argmax()]))!=(ref['best'],ref['k']):
            raise ArithmeticError('Pair reference changed')
        counts['supported'] += f
        counts['score'] += f*int(prob[j]!=ref['best'])
        counts['state'] += f*int(w.states(d.model,path)[-1]!=ref['k'])
        counts['strict'] += f*int((prob[j],edge.destination[j])!=(ref['best'],ref['k']))
    return dict(case=d.case,**{k:counts[k] for k in ['supported','unsupported','state','score','strict']})


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('output'))
    args = ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    pairs, timing = [], []
    for case in CASES:
        decoder = Decoder(case)
        pairs.append(pair_control(decoder))
        timing.extend(times(decoder,stream(case)))
        print(pairs[-1],flush=True)
    save(args.out/'controls.csv',timing)
    save(args.out/'pairs.csv',pairs)
