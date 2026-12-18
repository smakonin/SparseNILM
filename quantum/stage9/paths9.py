"""Forced intermediate searches and a separate hybrid terminal study."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from oracle9 import CASES, PRIMARY, SEED, Decoder, compress, save, stream
from trials9 import account, arrays, FIELDS
from controller import Bank, simulate
from trellis import exact, trace, winners
from truth import features, decode, measures
from boundary import use_search

POLICIES = {'fixed24':(24,), 'fixed16':(16,), 'adaptive4':(*PRIMARY,24),
            'adaptive2':(2,*PRIMARY,24)}


def empty():
    return Counter({k:0 for k in (*FIELDS,'runs','capacity','peak','qubit_phases',
                    'bit_phases','queries','reached_target','target_used','cpu_words',
                    'cpu_groups','address_misses')})


def reductions(a,b,first,counts,schedule,seed,hybrid,stats):
    """Return global edge indices. Only screened-in groups use a search."""
    chosen = first.copy()
    padded = np.array([1<<(int(n)-1).bit_length() for n in counts])
    allowed = np.array([use_search(int(n)) for n in counts]) if hybrid else counts>1
    if not allowed.all():
        cpu = np.flatnonzero(~allowed)
        stats['cpu_groups'] += len(cpu)
        stats['cpu_words'] += int(counts[cpu].sum())
        for j in cpu[counts[cpu]>1]:
            pos = first[j]
            sl = slice(pos,pos+counts[j])
            chosen[j] += int((a[sl]+b[sl]).argmin())
    for d in np.unique(padded[allowed]):
        group = np.flatnonzero((padded==d)&allowed)
        # A common width keeps the gate count and diffusion formula exact.
        offset = first[group,None]+np.arange(d)
        valid = np.arange(d)<counts[group,None]
        offset[~valid] = 0
        bank = Bank(np.where(valid,a[offset],0),np.where(valid,b[offset],0),
                    counts[group],schedule[-1],schedule)
        rows = np.arange(len(group))
        res = simulate(bank,schedule,rows,[*seed,int(d)])
        account(res,stats,bank,schedule,rows)
        chosen[group] += res['chosen']
        stats['address_misses'] += int((res['chosen']!=bank.levels[schedule[-1]].order[:,0]).sum())
    return chosen


def propagate(windows,schedule,seed,hybrid,stats):
    """Batched decisions. Carry each search's own scores and traceback."""
    target = schedule[-1]
    prev = [compress(w.initial,target) for w in windows]
    parents = [[] for w in windows]
    for t in range(6):
        layers = [w.layers[t] for w in windows]
        scores = [x[s.src] for x,s in zip(prev,layers,strict=True)]
        links = [compress(s.b,target) for s in layers]
        if hybrid:
            choices = [winners(a+b,s) for a,b,s in zip(scores,links,layers,strict=True)]
            stats['cpu_words'] += sum(map(len,scores))
            stats['cpu_groups'] += sum(len(s.count) for s in layers)
        else:
            sizes = [len(s.count) for s in layers]
            counts = np.concatenate([s.count for s in layers])
            first = np.cumsum(counts)-counts
            chosen = reductions(np.concatenate(scores),np.concatenate(links),first,counts,
                                schedule,[*seed,t],False,stats)
            chunks = np.split(chosen,np.cumsum(sizes)[:-1])
            offsets = np.cumsum([0]+[len(a) for a in scores[:-1]])
            choices = [ix-off for ix,off in zip(chunks,offsets,strict=True)]
        for j,ix in enumerate(choices):
            parents[j].append(layers[j].src[ix])
            prev[j] = scores[j][ix]+links[j][ix]
    last = [w.layers[-1] for w in windows]
    scores = [x[s.src] for x,s in zip(prev,last,strict=True)]
    links = [compress(s.b,target) for s in last]
    if hybrid:
        counts = np.array([len(x) for x in scores])
        first = np.cumsum(counts)-counts
        chosen = reductions(np.concatenate(scores),np.concatenate(links),first,counts,
                            schedule,[*seed,6],True,stats)-first
    else:
        chosen = [int((a+b).argmin()) for a,b in zip(scores,links,strict=True)]
        stats['cpu_words'] += sum(map(len,scores))
        stats['cpu_groups'] += len(scores)
    paths = []
    for w,s,prior,edge in zip(windows,last,parents,chosen,strict=True):
        dest = int(s.first.searchsorted(edge,side='right')-1)
        paths.append(trace(w,prior,s.src[edge])+[dest])
    return paths


def evaluate(task):
    case,hybrid = task
    decoder = Decoder(case)
    obs = stream(case)
    raw,truth,hidden = features(case)
    mode = 'terminal' if hybrid else 'interior'
    starts = list(range(0,len(obs)-7,7)) if hybrid else np.linspace(0,len(obs)-8,33,dtype=int)
    stats = {k:empty() for k in POLICIES}
    out = {k:[] for k in POLICIES}
    expected,selected = [],[]
    for pos in range(0,len(starts),256):
        windows = []
        for i in starts[pos:pos+256]:
            w = decoder.build(obs[i:i+8])
            if w is not None:
                windows.append(w)
                selected.extend(range(i,i+7))
        if not windows:
            continue
        ref = [exact(w)[0] for w in windows]
        for w,r in zip(windows,ref,strict=True):
            expected.extend(w.states(decoder.model,r)[1:])
        for name,schedule in POLICIES.items():
            counter = stats[name]
            paths = propagate(windows,schedule,[SEED,91,int(hybrid),sorted(CASES).index(case),pos],
                              hybrid,counter)
            for w,r,p in zip(windows,ref,paths,strict=True):
                counter['paths_changed'] += int(r!=p)
                counter['ends_changed'] += int(r[-1]!=p[-1])
                out[name].extend(w.states(decoder.model,p)[1:])
    base = decode(expected,raw['Km'])
    results,loads = [],[]
    for name,counter in stats.items():
        results.append(dict(case=case,mode=mode,policy=name,windows=len(starts),
                            supported=len(expected)//7,**counter))
        for item in measures(raw,truth[selected],hidden[selected],out[name],base):
            loads.append(dict(case=case,mode=mode,policy=name,**item))
    print(mode,case,len(expected)//7,[c['paths_changed'] for c in stats.values()],flush=True)
    return results,loads


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('output'))
    ap.add_argument('--jobs',type=int,default=1)
    args = ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    tasks = [(case,h) for h in (False,True) for case in sorted(CASES)]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(evaluate,tasks))
    for name,rows in zip(('paths','path_loads'),zip(*results),strict=True):
        save(args.out/(name+'.csv'),[r for group in rows for r in group])
