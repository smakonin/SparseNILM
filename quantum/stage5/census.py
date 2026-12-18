"""Exhaustive structural study over consecutive, transition-disjoint windows."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path

import numpy as np

from streams import CASES, LENGTHS, stream
from trellis import Decoder, SCALE, exact, final_candidates, padded_size, path_count
from experiment import save

CAP = np.array([0,1]+[math.ceil(16*math.sqrt(padded_size(i))) for i in range(2,16385)])


def study(case, out):
    data = stream(case)
    d = Decoder(case)
    results = []
    hist = []
    for n in LENGTHS:
        windows = Counter(tuple(data[i:i+n]) for i in range(0,len(data)-n+1,n-1))
        frequencies = np.zeros(len(CAP), np.int64)
        totals = Counter()
        paths, tail, end = [], [], []
        max_gap = 0.
        for obs,freq in windows.items():
            w = d.build(obs)
            if w is None:
                continue
            choices, cost, prefix = exact(w)
            ref, true_cost, _ = exact(w, True)
            k = path_count(w)
            layer = w.layers[-1]
            live = len(layer.src)
            shortlist = final_candidates(w,prefix)
            final_words = prefix[layer.src]+layer.b
            best = np.flatnonzero(final_words == cost)
            if not np.array_equal(best, shortlist[final_words[shortlist]==cost]):
                raise ArithmeticError('Terminal filter changed an optimum')
            if n>2:
                widths = np.concatenate([s.count for s in w.layers[:-1]])
                counts = np.bincount(widths)
                frequencies[:len(counts)] += freq*counts
            paths.extend([math.log2(k)]*freq)
            end.extend([live]*freq)
            tail.extend([len(shortlist)]*freq)
            totals['inspected'] += freq*w.inspected
            totals['forward'] += freq*w.forward_edges
            totals['work'] += freq*w.work
            totals['endpoint_miss'] += freq*(choices[-1]!=ref[-1])
            totals['path_miss'] += freq*(choices!=ref)
            if choices!=ref:
                score = w.log_initial[choices[0]]
                for t,step in enumerate(w.layers):
                    a = step.first[choices[t+1]]
                    b = a + step.count[choices[t+1]]
                    j = a + np.flatnonzero(step.src[a:b]==choices[t])[0]
                    score += step.log_b[j]
                max_gap = max(max_gap, float(score-true_cost))
            totals['terminal_cap'] += freq*int(CAP[live])
            totals['terminal_work'] += freq*live
            totals['filtered_cap'] += freq*int(CAP[len(shortlist)])
            totals['filtered_work'] += freq*len(shortlist)
            totals['hybrid_saving'] += freq*max(0,live-int(CAP[live]))
            totals['naive_better'] += freq*(16*math.sqrt(k) < w.work)
            totals['ideal_better'] += freq*(math.sqrt(k) < w.work)
        if not paths:
            raise ArithmeticError('No supported window')
        group = np.flatnonzero(frequencies)
        hist.extend(dict(case=case,length=n,predecessors=int(i),calls=int(frequencies[i]))
                    for i in group)
        prefix_cap = int(frequencies @ CAP)
        work = totals['work']
        if int(frequencies @ np.arange(len(CAP))) + totals['terminal_work'] != work:
            raise ArithmeticError('Edge tally mismatch')
        row = dict(case=case, length=n, windows=sum(windows.values()), distinct=len(windows),
                   unused_transitions=(len(data)-1)%(n-1), supported=len(paths),
                   inspected=totals['inspected'], forward_edges=totals['forward'], active_edges=work,
                   path_differences=totals['path_miss'], state_differences=totals['endpoint_miss'],
                   worst_bit_gap=max_gap, median_log2_paths=float(np.median(paths)),
                   max_log2_paths=max(paths), sqrt_paths_below_scan=totals['ideal_better'],
                   factor16_paths_below_scan=totals['naive_better'],
                   interior_groups=int(frequencies.sum()), max_predecessors=int(group.max(initial=0)),
                   interior_cap=prefix_cap, terminal_work=totals['terminal_work'],
                   terminal_cap=totals['terminal_cap'], largest_terminal=max(end),
                   filtered_work=totals['filtered_work'], filtered_cap=totals['filtered_cap'],
                   max_filtered=max(tail), hybrid_savings=totals['hybrid_saving'],
                   all_cap_ratio=(prefix_cap+totals['terminal_cap'])/work)
        results.append(row)
        print(case,n,'supported',len(paths),'active edges',work,flush=True)
    save(out/(case+'_census.csv'),results)
    save(out/(case+'_fan_in.csv'),hist)
    return results


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('output'))
    ap.add_argument('--jobs',type=int,default=1)
    args = ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        tasks = [pool.submit(study,c,args.out) for c in reversed(CASES)]
        save(args.out/'census.csv',[row for task in reversed(tasks) for row in task.result()])
