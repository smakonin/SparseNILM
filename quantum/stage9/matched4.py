"""Exact cost and error ceilings on the four-entry subset of the original workloads.

This diagnostic forces a search even on short lists. The comparison is between
quantum policies with the same integer verifier. It confers no advantage over a
direct scan and is not used to choose a schedule in the full experiments.
"""
import argparse
import csv
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

from controller import Bank
from exact4 import CASES, candidates, compress, read_case, save, signature
from oracle9 import ladder_cx, make_phase, phase_stats

# The second value gives the response to a marked loss.
POLICIES = {
    'fixed21': ((21,), 'raise'),
    **{f'hold{f}': ((f,), 'hold') for f in (2, 3, 4, 5, 6, 7, 8, 12)},
    'hold2reset': ((2,), 'reset'),
    'jump2': ((2, 21), 'raise'),
    'adaptive4': ((4, 8, 12, 21), 'raise'),
    'adaptive2': ((2, 4, 8, 12, 21), 'raise'),
}
MAX_FACTOR = 80


def exact_work(counts, response, max_budget):
    """Yield (denominator, end-rank weights, phase weights, read weight) by budget.

    t is work already spent after the initial uniform address. All path masses
    reaching t share denominator 4*8**t. A round consumes either one or two
    units. A path stopping one unit early has selected an unaffordable power.
    Cumulative costs use the same denominator as the end-rank distribution.
    """
    if not counts or response not in ('raise', 'reset', 'hold') or max_budget < 1:
        raise ValueError('Missing comparison, response or budget')
    if response == 'raise' and counts[-1] != (0, 1, 2, 3):
        raise ValueError('The last level must implement the exact target')
    if any(len(row) != 4 or any(not r <= m <= 3 for r,m in enumerate(row))
           for row in counts):
        raise ValueError('Invalid marked counts')
    arrivals = [Counter() for _ in range(max_budget + 2)]
    phase = [Counter() for _ in range(max_budget + 2)]
    reads = [0] * (max_budget + 2)
    for r in range(4):
        arrivals[0][0,r,True] = 1
    reads[0] = 4   # initial read at every address
    cum = [0] * (4 * len(counts))
    read_total = 0
    for t in range(max_budget):
        denominator = 4 << (3*t)
        end = [0]*4
        if t:
            # At t-1, a non-reset round chooses a one-iteration draw with
            # probability 1/2 and stops immediately with its incumbent.
            for (_,r,reset), mass in arrivals[t-1].items():
                if not reset:
                    end[r] += 4*mass
        for (level,r,reset),mass in arrivals[t].items():
            end[r] += mass
            m = counts[level][r]
            for k in range(1 if reset else 2):
                step = t+1+k
                # One branch with probability one or two branches with
                # probability 1/2. Each address has a multiple of 1/4 mass.
                unit = mass * (2 if reset else 1) * 8**k
                marked = unit * ((3-m)**2 if k else 1)
                incumbent = unit * ((1-m)**2 if k else 1)
                if k:
                    phase[step][4*level+r] += 4*unit
                reads[step] += 4*unit-incumbent
                new = arrivals[step]
                for j in range(r):
                    if marked:
                        new[level,j,True] += marked
                loss = 0 if response=='hold' else (m-r)*marked
                if loss:
                    new[level+int(response=='raise'),r,True] += loss
                rest = 4*unit-r*marked-loss
                if rest:
                    new[level,r,False] += rest
        if sum(end) != denominator or min(end)<0:
            raise ArithmeticError('Stopped probability mass')
        cum = [8*prev+phase[t][i] for i,prev in enumerate(cum)]
        read_total = 8*read_total+reads[t]
        yield denominator, tuple(end), tuple(cum), read_total


def materialize(check_circuits=False):
    """Construct every price in true target rank order, including rank zero."""
    inputs = []
    for case in sorted(CASES):
        model,pairs,_,_ = read_case(case)
        for x,y,frequency in pairs:
            a,b,dst,_ = candidates(model,x,y)
            if len(a)==4:
                inputs.append((compress(a,21),compress(b,21),np.asarray(dst),int(frequency)))
    fs = sorted({f for levels,_ in POLICIES.values() for f in levels})
    a,b = (np.stack([r[i] for r in inputs]) for i in (0,1))
    bank = Bank(a,b,np.full(len(inputs),4),21,fs)
    order = np.argsort(a+b,axis=1,kind='stable')
    prices = {f: bank.price(f,np.arange(len(inputs))[:,None],order)+ladder_cx(2)
              for f in fs}
    if check_circuits:
        for i,(x,y,_,_) in enumerate(inputs):
            for f in fs:
                for r,addr in enumerate(order[i]):
                    _,c = make_phase(x,y,21,f,int(addr))
                    if phase_stats(c)['cx_equivalent']+1 != prices[f][i,r]:
                        raise ArithmeticError(('Price',i,f,r))
        print('Checked',len(inputs)*4*len(fs),'incumbent and precision circuit costs.')
    return inputs, prices


def group_lists(inputs, prices, levels):
    """Equal mark counts give identical trajectories, but prices can differ."""
    groups = defaultdict(Counter)
    for i,(a,b,dst,weight) in enumerate(inputs):
        counts,order = signature(a,b,levels)
        group = groups[counts]
        group['weight'] += weight
        for r,old in enumerate(order):
            group['changed',r] += weight * int(dst[old]!=dst[order[0]])
            for l,f in enumerate(levels):
                group['price',4*l+r] += weight*int(prices[f][i,r])
    return groups


def by_policy(inputs, prices, levels, response):
    sums = defaultdict(Counter)
    for counts,group in group_lists(inputs,prices,levels).items():
        for budget,(den,rank,ph,reads) in enumerate(exact_work(counts,response,2*MAX_FACTOR),1):
            if budget%2:
                continue
            tot = sums[budget//2]
            tot['address'] += group['weight']*(den-rank[0])
            tot['joint'] += sum(group['changed',r]*v for r,v in enumerate(rank))
            tot['cx'] += sum(group['price',j]*v for j,v in enumerate(ph))
            tot['phases'] += group['weight']*sum(ph)
            tot['reads'] += group['weight']*reads
    return {f:{key:Fraction(num,4<<(3*(2*f-1))) for key,num in totals.items()}
            for f,totals in sums.items()}


def evaluate(out,reference,check_circuits=False):
    inputs,prices = materialize(check_circuits)
    calls = sum(t[-1] for t in inputs)
    if (len(inputs), calls) != (349,22683):
        raise ArithmeticError('Unexpected four-entry subset')
    curves = {name:by_policy(inputs,prices,*args) for name,args in POLICIES.items()}
    baseline = curves['fixed21'][20]
    errors = ('address','joint')
    checks = 0
    with reference.open(newline='') as fh:
        for row in csv.DictReader(fh):
            if row['case']!='all':
                continue
            current = curves[row['policy']][int(row['factor'])]
            for key in errors:
                if current[key]!=Fraction(row['exact_'+key]):
                    raise ArithmeticError((row['policy'],key,row['factor']))
                checks += 1
    if checks!=20:
        raise ArithmeticError('Missing original four-entry controls')
    out.mkdir(parents=True,exist_ok=True)
    all_rows,summary = [],[]
    for name,curve in curves.items():
        match = None
        previous = Fraction(0)
        for factor,v in sorted(curve.items()):
            if v['cx']<previous:
                raise ArithmeticError('A larger budget reduced the cumulative cost')
            previous = v['cx']
            matched = all(v[key]<=baseline[key] for key in errors)
            row = dict(policy=name,factor=factor,budget=2*factor,lists=len(inputs),calls=calls,
                       meets_both=int(matched),**{k:float(x) for k,x in v.items()},
                       saved_pct=100*float(1-v['cx']/baseline['cx']),
                       **{'exact_'+k:str(x) for k,x in v.items()})
            all_rows.append(row)
            if matched and match is None:
                match = row
        if match is None:
            match = {k:'' for k in all_rows[0]}
            match.update(policy=name,meets_both=0,lists=len(inputs),calls=calls)
        summary.append(match)
        print(name,*(match[k] for k in ('factor','address','joint','cx','reads','saved_pct')))
    save(out/'matched4_curve.csv',all_rows)
    save(out/'matched4.csv',summary)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('output'))
    parser.add_argument('--reference',type=Path,default=Path('output/exact4.csv'))
    parser.add_argument('--check-circuits',action='store_true')
    options = parser.parse_args()
    evaluate(options.out,options.reference,options.check_circuits)
