"""Decode an entire observation window using verified reversible phase circuits."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np

from streams import CASES, stream
from trellis import Decoder, compiler, exact, final_candidates, problem, trace, winners
from experiment import SEED, save
from qsv import search
from run import CircuitOracle, export, verify_score

MODES = ('all','terminal','filtered')


def reduction(left, right, rng, factor, totals, entries, step, dest):
    """Select a live edge using gate-derived signs. Return its local offset."""
    if len(right) == 1:
        totals['singletons'] += 1
        totals['cpu'] += 1
        return 0
    p = problem(left, right)
    make = compiler('packed')
    verify_score(p, make)
    oracle = CircuitOracle(p, make)
    budget = math.ceil(factor*math.sqrt(p.size))
    snap, = search(oracle, 1, [budget], rng)
    chosen = int(snap.address[0,0])
    invalid = chosen >= len(right)
    if invalid:
        chosen = 0
    phases = int(snap.phases[0,0])
    checks = int(snap.checks[0,0])+int(invalid)
    if sum(oracle.calls.values()) != phases:
        raise ArithmeticError('Incorrect phase tally')
    diffusion = phases*(1+12*(p.addr_bits-2) if p.addr_bits>=2 else 0)
    cx = oracle.totals['cx_equivalent']+diffusion
    qubits = max((stats['qubits'] for mask,stats in oracle.cache.values()), default=0)
    totals['peak_qubits'] = max(totals['peak_qubits'],qubits)
    record = dict(searches=1, phases=phases, checks=checks, fallbacks=int(invalid),
                  cx=cx, reads=oracle.totals['rom_cx_equivalent'], diffusion=diffusion,
                  verified_thresholds=len(oracle.cache))
    totals.update(record)
    entries.append(dict(observation=step, destination=dest, edges=len(right),
                        addresses=p.size, selected=chosen, phase_qubits=qubits, **record))
    return chosen


def decode(w, mode, factor=16, seed=SEED):
    if mode not in MODES:
        raise ValueError(mode)
    rng = np.random.default_rng(seed)
    totals = Counter()
    steps, back = [], []
    score = w.initial
    for t,layer in enumerate(w.layers[:-1], start=2):
        left = score[layer.src]
        if mode=='all':
            win = []
            for j,(i,count) in enumerate(zip(layer.first,layer.count,strict=True)):
                end = i+count
                offset = reduction(left[i:end],layer.b[i:end],rng,factor,totals,steps,t,j)
                win.append(int(i)+offset)
            win = np.array(win)
        else:
            win = winners(left+layer.b,layer)
            totals['cpu'] += len(left)
        score = left[win]+layer.b[win]
        back.append(layer.src[win])
    last = w.layers[-1]
    ids = final_candidates(w,score) if mode=='filtered' else np.arange(len(last.src))
    left = score[last.src[ids]]
    right = last.b[ids]
    k = reduction(left,right,rng,factor,totals,steps,len(w.layers)+1,-1)
    final_edge = int(ids[k])
    prev = int(last.src[final_edge])
    end = int(np.searchsorted(last.first,final_edge,side='right')-1)
    predicted = trace(w,back,prev)+[end]
    cost = int(left[k]+right[k])
    ref, expected, _ = exact(w)
    if cost < expected:
        raise ArithmeticError('Cost below the exact minimum')
    counts = {key:totals[key] for key in ('cpu','singletons','searches','checks','phases',
              'fallbacks','peak_qubits','verified_thresholds','reads','diffusion','cx')}
    result = dict(mode=mode, seed=seed, factor=factor, active_edges=w.work,
                  terminal_edges=len(last.src), terminal_candidates=len(ids),
                  path_correct=predicted==ref, endpoint_correct=predicted[-1]==ref[-1],
                  predicted_word=cost, optimal_word=expected, **counts,
                  query_proxy=totals['cpu']+totals['checks']+totals['phases'])
    return result, predicted, steps, left, right, ids


def run(case, start, length, modes, factor, seed, out, qasm):
    d = Decoder(case)
    obs = stream(case)[start:start+length]
    if len(obs)!=length:
        raise ValueError('Window beyond the end of the recording')
    w = d.build(obs)
    if w is None:
        raise ValueError('No supported path for this window')
    tag = f'{case}_{start}_{length}'
    out.mkdir(parents=True,exist_ok=True)
    rows = []
    for mode in modes:
        row, pred, steps, left, right, ids = decode(w,mode,factor,seed)
        rows.append(dict(case=case, start=start, length=length, **row))
        print(tag,mode,row,flush=True)
        name = tag+'_'+mode
        if steps:
            save(out/(name+'_calls.csv'), steps)
        path = dict(observations=obs, prediction=w.states(d.model,pred),
                    reference=w.states(d.model,exact(w)[0]),
                    original_terminal_edges=w.layers[-1].edge[ids].tolist())
        (out/(name+'_path.json')).write_text(json.dumps(path,indent=2)+'\n')
        if qasm and len(ids)>1:
            p = problem(left,right)
            make = compiler('packed')
            export(make(p,0),out/(name+'_phase_0'))
            export(make(p),out/(name+'_score'))
    save(out/(tag+'_gates.csv'),rows)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--case',choices=CASES,default='week_02')
    ap.add_argument('--start',type=int,default=0)
    ap.add_argument('--length',type=int,default=8)
    ap.add_argument('--modes',nargs='+',choices=MODES,default=MODES)
    ap.add_argument('--factor',type=int,default=16)
    ap.add_argument('--seed',type=int,default=SEED)
    ap.add_argument('--out',type=Path,default=Path('output'))
    ap.add_argument('--qasm',action='store_true')
    args = ap.parse_args()
    if not 2<=args.length<=128 or min(args.start,args.seed)<0 or args.factor<1:
        ap.error('Use 2 to 128 observations, nonnegative start and seed and a positive factor')
    run(args.case,args.start,args.length,args.modes,args.factor,args.seed,args.out,args.qasm)
