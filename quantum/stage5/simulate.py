"""Ideal sparse maximum finding at each Viterbi reduction, with traceback."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path

import numpy as np

from streams import CASES, LENGTHS, stream
from trellis import Decoder, exact, padded_size
from experiment import SEED, save
from qsv import marked_probability, search

FACTORS = (1,2,4,8,16,32)


class Ranked:
    """Simulate by rank. A stable total order makes the rank law score-independent."""
    def __init__(self, live, width):
        self.live = live
        self.width = width
        self.size = len(live)

    def sample(self, row, incumbent, steps, rng):
        count = np.minimum(incumbent, self.live[row])
        prob = marked_probability(count, self.width, steps)
        hit = rng.random(len(row)) < prob
        span = np.where(hit, count, self.width-count)
        return np.where(hit,0,count) + (rng.random(len(row))*span).astype(np.int32)

    def better(self, row, candidate, old):
        return (candidate < self.live[row]) & (candidate < old)


def draws(sizes, trials, rng, factors=FACTORS):
    """Draw independent final ranks and query counts for each reduction.

    A singleton costs one classical evaluation. If all measurements miss
    support, explicitly evaluate the first live edge and charge one check.
    """
    shape = (len(factors),len(sizes),trials)
    ranks = np.zeros(shape,np.int32)
    phases = np.zeros(shape,np.int32)
    checks = np.ones(shape,np.int32)
    widths = np.array([padded_size(n) for n in sizes])
    for width in np.unique(widths):
        if width == 1:
            continue
        subset = np.flatnonzero(widths==width)
        caps = [math.ceil(f*math.sqrt(width)) for f in factors]
        for start in range(0,len(subset),2048):
            ix = subset[start:start+2048]
            live = sizes[ix]
            result = search(Ranked(live,int(width)),trials,caps,rng)
            for t, snap in enumerate(result):
                invalid = snap.address >= live[:,None]
                ranks[t,ix] = np.where(invalid,-1,snap.address)
                checks[t,ix] = snap.checks + invalid
                phases[t,ix] = snap.phases
    return ranks, phases, checks


def choose(values, first, counts, ranks):
    """Take the sampled order statistic in each group. Preserve address ties."""
    low = np.minimum.reduceat(values,first,axis=0)
    pos = np.arange(len(values),dtype=np.int32)[:,None]
    ties = values == np.repeat(low,counts,axis=0)
    edge = np.minimum.reduceat(np.where(ties,pos,len(values)),first,axis=0)
    g,t = np.nonzero(ranks!=0)
    if len(g):
        for width in np.unique(counts[g]):
            use = counts[g]==width
            group,trial = g[use],t[use]
            offset = first[group]
            order = np.argsort(values[offset[:,None]+np.arange(width),trial[:,None]],
                               axis=1,kind='stable')
            rank = ranks[group,trial]
            picked = order[np.arange(len(rank)),rank]
            edge[group,trial] = offset + np.where(rank<0,0,picked)
    return edge


def propagate(w, ranks):
    """Each trajectory keeps its own survivor costs, parents and final path."""
    trials = ranks.shape[1]
    batch = np.arange(trials)
    prev = np.broadcast_to(w.initial[:,None],(len(w.initial),trials))
    parents = []
    at = 0
    for layer in w.layers[:-1]:
        values = prev[layer.src]+layer.b[:,None]
        stop = at+len(layer.first)
        edges = choose(values,layer.first,layer.count,ranks[at:stop])
        parents.append(layer.src[edges])
        prev = values[edges,batch]
        at = stop
    if at+1 != len(ranks):
        raise ValueError('Incorrect number of reductions')
    last = w.layers[-1]
    values = prev[last.src]+last.b[:,None]
    chosen = choose(values,np.array([0]),np.array([len(values)]),ranks[-1:])[0]
    path = [np.searchsorted(last.first,chosen,side='right')-1, last.src[chosen]]
    for parent in reversed(parents):
        path.append(parent[path[-1],batch])
    return np.stack(path[::-1]), values[chosen,batch]


def locations(data, length):
    return (0,(len(data)-length)//2,len(data)-length)


def simulate_case(task):
    case, trials, out = task
    d = Decoder(case)
    data = stream(case)
    rows = []
    for length in LENGTHS:
        for offset in locations(data,length):
            w = d.build(data[offset:offset+length])
            if w is None:
                continue
            path,cost,_ = exact(w)
            sizes = np.concatenate([s.count for s in w.layers[:-1]]+
                                   [np.array([len(w.layers[-1].src)])])
            if sizes.sum()!=w.work:
                raise ArithmeticError('Group tally')
            for seed in (SEED,SEED+1):
                rng = np.random.default_rng([seed,int(case[-2:]),int(case.startswith('week')),
                                             length,offset])
                ranks,phases,checks = draws(sizes,trials,rng)
                for k,factor in enumerate(FACTORS):
                    pred,scores = propagate(w,ranks[k])
                    if np.any(scores<cost):
                        raise ArithmeticError('Trajectory beat exact Viterbi')
                    different = np.any(pred != np.asarray(path)[:,None],axis=0)
                    terminal = ranks[k,-1]
                    # Classical prefix, stochastic last update with the same random ranks.
                    last = w.layers[-1]
                    chosen_final = last.first[path[-1]] + np.flatnonzero(
                        last.src[last.first[path[-1]]:last.first[path[-1]]+last.count[path[-1]]]
                        == path[-2])[0]
                    hybrid_q = phases[k,-1]+checks[k,-1]
                    hybrid_fail = np.where(terminal<0,chosen_final!=0,terminal!=0)
                    # Exploratory switch. Charge a possible fallback and require
                    # a strict query saving before assigning a group to search.
                    use = np.array([math.ceil(factor*math.sqrt(padded_size(i)))+1 < i
                                    for i in sizes])
                    switch_queries = int((phases[k,use]+checks[k,use]).sum()
                                         + sizes[~use].sum()*trials)
                    if use[:-1].any():
                        mixed,_ = propagate(w,np.where(use[:,None],ranks[k],0))
                        switch_errors = int(np.any(mixed!=np.asarray(path)[:,None],axis=0).sum())
                    else:
                        switch_errors = int(hybrid_fail.sum()) if use[-1] else 0
                    rows.append(dict(case=case,length=length,offset=offset,seed=seed,factor=factor,
                        trials=trials,edges=w.work,groups=len(sizes),terminal_edges=int(sizes[-1]),
                        phases=int(phases[k].sum()),checks=int(checks[k].sum()),
                        fallbacks=int((ranks[k]<0).sum()),path_misses=int(different.sum()),
                        state_misses=int((pred[-1]!=path[-1]).sum()),score_misses=int((scores!=cost).sum()),
                        switched_groups=int(use.sum()),switched_queries=switch_queries,
                        switched_misses=switch_errors,terminal_only_misses=int(hybrid_fail.sum()),
                        terminal_only_queries=int(hybrid_q.sum()+trials*(w.work-sizes[-1]))))
        print(case,length,flush=True)
    save(out/(case+'_simulation.csv'),rows)
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('output'))
    ap.add_argument('--jobs',type=int,default=1)
    ap.add_argument('--trials',type=int,default=16,help='per seed and sampled window')
    args = ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        tasks = [pool.submit(simulate_case,(c,args.trials,args.out)) for c in reversed(CASES)]
        save(args.out/'simulation.csv',[row for task in reversed(tasks) for row in task.result()])
