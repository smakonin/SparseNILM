"""Simulate balanced HMM windows, propagating sampled costs and traceback pointers."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path

import numpy as np

from boundary import SEED, cap, padded_size, save
from synthetic import Balanced, SCENARIOS
from simulate import Ranked
from qsv import search


def update(previous,src,b,ranks=None):
    words = previous[src]+b
    choices = words.argmin(axis=1)
    if ranks is not None:
        ix = np.flatnonzero(ranks>0)
        if len(ix):
            order = np.argsort(words[ix],axis=1,kind='stable')
            choices[ix] = order[np.arange(len(ix)),ranks[ix]]
        choices[ranks<0] = 0
    row = np.arange(len(src))
    return words[row,choices],src[row,choices]


def reference(model):
    states = [model.initial]
    parents = []
    for step in range(len(model.obs)-1):
        score,parent = update(states[-1],*model.layer(step))
        states.append(score)
        parents.append(parent)
    return states,parents


def traceback(score, parents):
    j = int(score.argmin())
    path = [j]
    for table in reversed(parents):
        j = int(table[j])
        path.append(j)
    return tuple(reversed(path))


def run_path(model, ref, ranks):
    """An unchanged score vector can reuse the identical deterministic update."""
    scores, parents = ref
    previous = scores[0]
    history = []
    for step in range(len(model.obs)-1):
        rank = ranks[step] if step<len(ranks) else None
        same = previous is scores[step] or np.array_equal(previous,scores[step])
        if same and (rank is None or not rank.any()):
            previous,parent = scores[step+1],parents[step]
        else:
            previous,parent = update(previous,*model.layer(step),rank)
        history.append(parent)
    return traceback(previous,history),int(previous.min())


def case(task):
    (s,k,bins),seed,trials,targets = task
    model = Balanced(s,k,bins,seed)
    n,m = model.live,model.m
    ref = reference(model)
    best = traceback(ref[0][-1],ref[1])
    expected = int(ref[0][-1].min())
    groups = m*(len(model.obs)-2)
    policies = {'factor8':cap(n,8),'target001':targets[n],'factor16':cap(n)}
    limits = sorted(set(policies.values()))
    rng = np.random.default_rng([seed,6,5,s,k,bins])
    oracle = Ranked(np.full(groups,n),padded_size(n))
    results = dict(zip(limits,search(oracle,trials,limits,rng),strict=True))
    rows = []
    for label,budget in policies.items():
        use = budget+1<n
        snap = results[budget]
        invalid = snap.address>=n
        ranks = np.where(invalid,-1,snap.address).reshape(-1,m,trials)
        checks = int(snap.checks.sum()+invalid.sum())
        phases = int(snap.phases.sum())
        path_bad = state_bad = score_bad = 0
        for t in range(trials):
            path,score = run_path(model,ref,ranks[:,:,t])
            if score<expected:
                raise ArithmeticError('Found a score below optimum')
            path_bad += path!=best
            state_bad += path[-1]!=best[-1]
            score_bad += score!=expected
        cost = (groups+m)*n*trials
        charged = phases+checks+m*n*trials
        rows.append(dict(states=s,degree=k,bins=bins,seed=seed,policy=label,budget=budget,
                     live=n,destinations=m,trials=trials,groups=groups,switched=int(use),
                     local_failures=int(np.count_nonzero(ranks)),fallbacks=int(invalid.sum()),
                     trials_with_local_failure=int(np.any(ranks!=0,axis=(0,1)).sum()),
                     path_failures=path_bad,score_failures=score_bad,state_failures=state_bad,
                     classical=cost,checks=checks,phases=phases,forced_queries=charged,
                     switched_queries=charged if use else cost,switched_failures=path_bad if use else 0))
    print(s,k,bins,seed,flush=True)
    return rows


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('output'))
    ap.add_argument('--jobs',type=int,default=1)
    ap.add_argument('--trials',type=int,default=32)
    args = ap.parse_args()
    with (args.out/'accuracy.csv').open() as f:
        targets = {int(r['n']):int(r['cap']) for r in csv.DictReader(f) if float(r['target'])==0.001}
    jobs = [(s,seed,args.trials,targets) for s in SCENARIOS for seed in (SEED,SEED+1)]
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = [row for block in pool.map(case,jobs) for row in block]
    save(args.out/'paths.csv',rows)
