"""Numerical dynamic program for the exact finite-budget rank process."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path

import numpy as np

from boundary import FACTORS, cap, save, use_search
from qsv import marked_probability


def growth(width):
    value = 1.
    result = []
    while value < math.sqrt(width):
        result.append(math.ceil(value))
        value = min(math.sqrt(width),1.2*value)
    return result+[math.ceil(value)]


def solve(width, factors=FACTORS, thresholds=None):
    """Integrate over every iteration draw and measurement from every rank.

    The three expectations are unspent budget, missing rank zero and never
    improving from the initial rank. The last gives the fallback probability
    from padding. Keep one ring buffer of the most recent residual budgets.
    """
    if width < 2 or width & (width-1):
        raise ValueError('Use a power of two >= 2')
    sizes = growth(width)
    ring = max(sizes)+1
    ranks = np.arange(width)
    costs = np.arange(1,ring)
    prob = marked_probability(ranks[None,:],width,costs[:,None]-1)
    state = np.zeros((ring,len(sizes),3,width))
    lower = np.zeros((ring,2,width))
    terminal = np.zeros((3,width))
    terminal[1] = ranks>0
    terminal[2] = 1
    state[0] = terminal
    # A successful measurement at rank r is uniform on 0..r-1.
    lower[0,1,1:] = (ranks[1:]-1)/ranks[1:]
    targets = {cap(width,f)-1:f for f in factors}
    rows = []
    last = np.arange(width//2,width)
    live = last+1
    padded = 1-live/width
    extra = np.minimum(live,width-1)
    if thresholds:
        unseen = {level:np.ones(len(live),bool) for level in thresholds}
    for t in range(1,max(targets)+1):
        slot = t%ring
        terminal[0] = t
        valid = min(t,ring-1)
        before = (t-costs[:valid])%ring
        good = np.cumsum(prob[:valid,None,:]*lower[before],axis=0)
        for s,options in enumerate(sizes):
            count = min(valid,options)
            next_s = min(s+1,len(sizes)-1)
            past = state[before[:count],next_s]
            bad = ((1-prob[:count,None,:])*past).sum(axis=0)
            bad[:2] += good[count-1]
            state[slot,s] = (bad + (options-count)*terminal)/options
        root = state[slot,0]
        lower[slot,:,1:] = np.cumsum(root[:2,:-1],axis=1)/ranks[1:]
        if t not in targets and not thresholds:
            continue
        cumulative = np.cumsum(root[:2],axis=1)
        if thresholds:
            unused,error = cumulative[:,last]/width + padded*root[:2,extra]
            fallback = padded*root[2,extra]
            for level,waiting in unseen.items():
                crossed = waiting & (error<=level)
                for i in np.flatnonzero(crossed):
                    mean = t+1-unused[i]+fallback[i]
                    rows.append(dict(n=live[i],width=width,target=level,cap=t+1,
                                     queries=mean,error_upper=error[i],
                                     lower_mean=int(mean<live[i]),switch=int(t+2<live[i])))
                waiting[crossed] = False
            if not any(a.any() for a in unseen.values()):
                break
            continue
        for n in range(width//2+1,width+1):
            unused,miss = cumulative[:,n-1]/width
            fallback = 0.
            if n<width:
                unused,miss = (unused,miss) + (1-n/width)*root[:2,n]
                fallback = (1-n/width)*root[2,n]
            expected = 1+t-unused+fallback
            rows.append(dict(n=n,width=width,factor=targets[t],cap=1+t,queries=expected,
                             savings_pct=100*(1-expected/n),error_upper=miss,
                             fallback=fallback,switched=int(use_search(n,targets[t]))))
    return rows


def accuracy(width):
    return solve(width,thresholds=(1e-2,1e-3,1e-4,1e-5,1e-6))


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--jobs',type=int,default=1)
    ap.add_argument('--out',type=Path,default=Path('output'))
    args = ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        widths = [2**i for i in range(10,0,-1)]
        sets = list(pool.map(solve,widths))
        targets = list(pool.map(accuracy,widths))
        save(args.out/'accuracy.csv',[r for block in reversed(targets) for r in block])
    rows = [r for group in reversed(sets) for r in group]
    save(args.out/'expected.csv',rows)
    for f in FACTORS:
        print(f, next((r['n'] for r in rows if r['factor']==f and r['queries'] < r['n']),None))
