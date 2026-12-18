"""Charge actual packed read circuits and time the matching host operations."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from boundary import SEED, cap, save, use_search
from synthetic import Balanced
from streams import stream
from trellis import Decoder, compiler, problem, reduce_ids, subset
from circuits import reduction
from gates import execute
from replay_frontier import Meter, phase_costs
from qsv import search
from run import export, phase_stats, verify_score

SIZES = (60,120,192,251,252,256,257,355,356,364,365,384,512,513,514,768,1024,2048,4096)


def row(n):
    """Fourth transition, first destination. Give the control identical inputs."""
    return Balanced(max(1024,n),n,1,SEED).lists(3,0)


def observed_row():
    """First 60-way interior comparison in the 4-reading paper_15 census."""
    d = Decoder('paper_15')
    data = stream(d.case)
    for start in range(0,len(data)-3,3):
        w = d.build(data[start:start+4])
        if w is None or all(layer.count.max()<60 for layer in w.layers[:-1]):
            continue
        prev = w.initial
        for j,s in enumerate(w.layers[:-1]):
            hit = np.flatnonzero(s.count==60)
            if len(hit):
                index = hit[0]
                pos = s.first[index]
                print('Real comparison',d.case,start,j,int(index),flush=True)
                return prev[s.src[pos:pos+60]],s.b[pos:pos+60]
            prev = np.minimum.reduceat(prev[s.src]+s.b,s.first)
    raise ValueError('Expected a 60-predecessor comparison')


def time_us(fn, times):
    values = []
    fn()
    for _ in range(5):
        begin = perf_counter_ns()
        for i in range(times):
            fn()
        values.append((perf_counter_ns()-begin)/(times*1000))
    return median(values)


def filtered(a,b):
    p = problem(a,b)
    ids = reduce_ids(p,'frontier')
    return int(ids[(a[ids]+b[ids]).argmin()])


def measure(a,b,label,out,qasm=False):
    n = len(a)
    p = problem(a,b)
    ids = reduce_ids(p,'frontier')
    make = compiler('packed')
    def scan():
        return int((a+b).argmin())

    def compile_first():
        return make(problem(a,b),0)

    if filtered(a,b)!=scan():
        raise ArithmeticError('Pruned optimum')
    scan_us = time_us(scan,500)
    filter_us = time_us(lambda:filtered(a,b),10)
    compile_us = time_us(compile_first,1)
    totals = Counter()
    chosen = reduction(a,b,np.random.default_rng(SEED),16,totals,[],5,0)
    read,cost = phase_costs(p)
    first = make(p,0)
    np.testing.assert_array_equal(execute(first),p.better_mask(0))
    if phase_stats(first)['cx_equivalent']!=cost[0]:
        raise ArithmeticError('Phase count mismatch')
    rng = np.random.default_rng([SEED,6,42,n])
    trials = 1024
    words,valid = p.reference()
    scores = np.where(valid,(1<<p.score_bits)-words,0)[None,:]
    meter = Meter(scores,cost[None,:])
    snap, = search(meter,trials,[cap(n)],rng)
    invalid = snap.address>=n
    phases = float(snap.phases.mean())
    checks = float(snap.checks.mean()+invalid.mean())
    mean_cx = float(meter.total[0]/trials)
    if qasm and n in (365,512):
        for name,indices in [('full',np.arange(n)),('filtered',ids)]:
            small = subset(p,indices)
            stem = label+'_'+str(n)+'_'+name
            score,_,_ = verify_score(small,make)
            export(score,out/(stem+'_score'))
            export(make(small,0),out/(stem+'_phase_0'))
            (out/(stem+'_mapping.json')).write_text(json.dumps(
                dict(local_to_original=indices.tolist(),left=a[indices].tolist(),
                     right=b[indices].tolist(),fractional_bits=24),indent=2)+'\n')
    return dict(sample=label,n=n,width=p.size,switched=int(use_search(n)),retained=len(ids),
                qubits=first.n,read_cx=read,first_phase_cx=cost[0],depth=first.stats()['depth'],
                sample_cx=totals['cx'],sample_hit=chosen==scan(),trials=trials,
                misses=int((np.where(invalid,0,snap.address)!=scan()).sum()),
                phases=phases,checks=checks,mean_cx=mean_cx,read_fraction=read*phases/mean_cx,
                phase_ceiling=(n-checks)/phases,scan_us=scan_us,filter_scan_us=filter_us,
                first_compile_us=compile_us)


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('output'))
    ap.add_argument('--qasm',action='store_true')
    args = ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    rows = [measure(*observed_row(),'paper_15',args.out)]
    for n in SIZES:
        result = measure(*row(n),'balanced',args.out,args.qasm)
        print(n,result['retained'],result['mean_cx'],flush=True)
        rows.append(result)
    save(args.out/'cost.csv',rows)
