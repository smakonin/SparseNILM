"""Derive summary tables from the independently reproducible experiment files."""
import argparse
from collections import Counter
import csv
import math
from pathlib import Path

import numpy as np

from boundary import FACTORS, intervals, save
from streams import CASES


def load(folder, name):
    with (folder/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def blocks(values):
    ranges = []
    for n in sorted(values):
        if ranges and n==ranges[-1][-1]+1:
            ranges[-1][-1] = n
        else:
            ranges.append([n,n])
    return ' | '.join(f'{lo}-{hi}' if lo!=hi else str(lo) for lo,hi in ranges)


def random_switch(size,degree,live):
    """Random incoming support of size degree, conditioned on live previous states."""
    def log_choose(n,k):
        return math.lgamma(n+1)-math.lgamma(k+1)-math.lgamma(n-k+1)
    first = max(0,degree-(size-live))
    valid = np.arange(first,min(degree,live)+1)
    logs = np.array([log_choose(live,int(n))+log_choose(size-live,degree-int(n)) for n in valid])
    weight = np.exp(logs-logs.max())
    weight /= weight.sum()
    selected = np.zeros(len(valid),bool)
    for a,b in intervals(16,size):
        selected |= (valid>=a)&(valid<=b)
    if not math.isclose(float(valid@weight),degree*live/size,rel_tol=1e-9):
        raise ArithmeticError('Unexpected mean')
    return float(weight[selected].sum())


def totals(rows,k):
    return sum(int(r[k]) for r in rows)


def summarize(folder):
    expected = load(folder,'expected')
    targets = load(folder,'accuracy')
    sweep = load(folder,'sweep')
    baseline = Counter()
    for c in CASES:
        for r in load(folder,'real/'+c+'_fan_in'):
            baseline[int(r['predecessors'])] += int(r['calls'])
    limits = []
    for factor in FACTORS:
        exact = [r for r in expected if int(r['factor'])==factor]
        sim = [r for r in sweep if int(r['factor'])==factor]
        policy = intervals(factor)
        mean = [int(r['n']) for r in exact if float(r['queries'])<int(r['n'])]
        first = min((int(r['n']) for r in sim if int(r['reliable_saving'])),default=None)
        limits.append(dict(factor=factor,mean_saving_to_1024=blocks(mean),
                           first_switch=policy[0][0],continuous_from=policy[-1][0],
                           first_tested_screen=first,simulated=totals(sim,'trials'),
                           misses=totals(sim,'misses')))
    save(folder/'boundaries.csv',limits)
    selected = []
    for level in (1e-2,1e-3,1e-4,1e-5,1e-6):
        part = [r for r in targets if float(r['target'])==level]
        mean = [int(r['n']) for r in part if int(r['lower_mean'])]
        strict = [int(r['n']) for r in part if int(r['switch'])]
        interior = sum(n*cnt for n,cnt in baseline.items())
        saved = sum(baseline[int(r['n'])]*(int(r['n'])-float(r['queries']))
                    for r in part if int(r['switch']))
        risks = sum(baseline[int(r['n'])]*float(r['error_upper'])
                    for r in part if int(r['switch']))
        selected.append(dict(error_target=level,mean_saving_to_1024=blocks(mean),
                             first_switch=min(strict),switch_to_1024=blocks(strict),
                             original_groups=sum(baseline.values()),original_max=max(baseline),
                             original_eligible=sum(baseline[i] for i in strict),
                             original_edges=interior,expected_saved=saved,
                             saving_pct=100*saved/interior,expected_local_failures_upper=risks))
    save(folder/'accuracy_summary.csv',selected)
    path_results = load(folder,'paths')
    results = []
    for policy in ['factor8','target001','factor16']:
        active = [r for r in path_results if r['policy']==policy and int(r['switched'])]
        attempts = sum(int(r['trials'])*int(r['groups']) for r in active)
        results.append(dict(policy=policy,designs=len(active)//2,windows=totals(active,'trials'),
                            searches=attempts,local_misses=totals(active,'local_failures'),
                            windows_with_any_error=totals(active,'trials_with_local_failure'),
                            path_misses=totals(active,'path_failures'),
                            endpoint_misses=totals(active,'state_failures'),
                            savings_pct=100*(1-totals(active,'forced_queries')/totals(active,'classical'))))
    save(folder/'policy_summary.csv',results)
    sensitivity = []
    for row in load(folder,'grid'):
        prob = random_switch(int(row['states']),int(row['degree']),int(row['compatible_states']))
        sensitivity.append(dict(states=row['states'],degree=row['degree'],bins=row['bins'],
                                mean_live=row['live'],balanced_switch=row['switch'],
                                random_switch_probability=prob))
    save(folder/'sensitivity.csv',sensitivity)
    print(results[-1])


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('output'))
    summarize(ap.parse_args().out)
