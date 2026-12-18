"""Matched score circuits and paired search accounting for Stage 7."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from layouts import LAYOUTS, SEED, cap, fit, make_layout, problem, save, use_search
from factors import path
from cost import observed_row, row
from gates import execute
from verify import operands
from replay_frontier import Meter, phase_costs
from qsv import search
from run import CircuitOracle, export, phase_stats, verify_score

SIZES = (60,120,256,365,512,513,1024,2048,4096)
TRIALS = 1024


def run_search(p, n, costs, trials):
    """Exactly the Stage 6 seed, amplitude model, fallback rule and budget."""
    words,valid = p.reference()
    reference = int(words[:n].argmin())
    scores = np.where(valid,(1<<p.score_bits)-words,0)[None,:]
    meter = Meter(scores,costs[None,:])
    rng = np.random.default_rng([SEED,6,42,n])
    snap, = search(meter,trials,[cap(n)],rng)
    invalid = snap.address>=n
    chosen = np.where(invalid,0,snap.address)
    return dict(trials=trials,misses=int((chosen!=reference).sum()),
                fallbacks=int(invalid.sum()),phases=float(snap.phases.mean()),
                checks=float(snap.checks.mean()+invalid.mean()),
                mean_cx=float(meter.total[0]/trials))


def trajectory(p,n,make,costs):
    oracle = CircuitOracle(p,make)
    snap, = search(oracle,1,[cap(n)],np.random.default_rng(SEED))
    addr = int(snap.address[0,0])
    phases = int(snap.phases[0,0])
    if phases!=sum(oracle.calls.values()):
        raise ArithmeticError('Lost Grover iterations')
    for k,(_,stats) in oracle.cache.items():
        if stats['cx_equivalent']!=costs[k]:
            raise ArithmeticError('Meter disagrees with actual circuit')
    diffusion = 1+12*(p.addr_bits-2) if p.addr_bits>=2 else 0
    return dict(sample_winner=addr if addr<n else 0,sample_phases=phases,
                sample_checks=int(snap.checks[0,0])+int(addr>=n),
                sample_thresholds=len(oracle.cache),
                sample_cx=oracle.totals['cx_equivalent']+diffusion*phases)


def compare(a,b,label,folder,*,trials=TRIALS,qasm=False,layouts=LAYOUTS):
    n = len(a)
    p = problem(a,b)
    base_read,costs = phase_costs(p)
    base = run_search(p,n,costs,trials)
    ref = int((a+b).argmin())
    if layouts[0]!='packed':
        raise ValueError('Start with the packed reference')
    rows = []
    for name in layouts:
        make = make_layout(name)
        clean,_,_ = verify_score(p,make)
        operands(p,clean)
        times = []
        for _ in range(3):
            start = perf_counter_ns()
            first = make(p,0)
            times.append((perf_counter_ns()-start)/1000)
        operands(p,first)
        np.testing.assert_array_equal(execute(first),p.better_mask(0))
        stats = phase_stats(first)
        read = stats['rom_cx_equivalent']
        # All comparator, diffusion and arithmetic gates are unchanged.
        delta = read-base_read
        if costs[0]+delta!=stats['cx_equivalent'] or (name=='packed' and delta):
            raise ArithmeticError('Unexpected gates outside lookup')
        sample = trajectory(p,n,make,costs+delta)
        if rows:
            for k,v in sample.items():
                expected = rows[0][k] + (delta*sample['sample_phases'] if k=='sample_cx' else 0)
                if expected!=v:
                    raise ArithmeticError('Different trajectory')
        mean = base['mean_cx'] + delta*base['phases']
        result = dict(sample=label,n=n,width=p.size,switched=int(use_search(n)),layout=name,
                      prefix_fit=int(fit(a) is not None),link_fit=int(fit(b) is not None),
                      qubits=first.n,read_cx=read,first_phase_cx=stats['cx_equivalent'],
                      depth=stats['depth'],first_ccx=stats['ccx'],
                      compile_us=median(times),winner=ref,**sample,**base)
        result.update(mean_cx=mean,read_fraction=read*base['phases']/mean,
                      saving=1-mean/base['mean_cx'])
        rows.append(result)
        if qasm and ((label=='paper_15' and name in ('tree','row')) or
                     (n==512 and ((label=='balanced' and name=='bank4') or
                                  (label in ('independent','mixed') and name=='partials')))):
            stem = f'{label}_{n}_{name}'
            export(clean,folder/(stem+'_score'))
            export(first,folder/(stem+'_phase_0'))
            (folder/(stem+'_words.json')).write_text(json.dumps(dict(
                prefix=a.tolist(),link=b.tolist(),fractional_bits=24,incumbent=0,
                layout=name),indent=2)+'\n')
    return rows


def main(folder,qasm=False):
    folder.mkdir(parents=True,exist_ok=True)
    rows = compare(*observed_row(),'paper_15',folder,qasm=qasm)
    for label in ('balanced','independent','mixed'):
        for n in SIZES if label=='balanced' else (256,512,1024):
            if label=='balanced':
                a,b = row(n)
            else:
                records,_,_ = path(n,mixed=label=='mixed')
                a,b = records[3][2:4]
            results = compare(a,b,label,folder,qasm=qasm)
            best = min(results,key=lambda r:r['mean_cx'])
            print(label,n,best['layout'],best['qubits'],best['saving'],flush=True)
            rows.extend(results)
            save(folder/'layouts.csv',rows)


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('output'))
    ap.add_argument('--qasm',action='store_true')
    args = ap.parse_args()
    main(args.out,args.qasm)
