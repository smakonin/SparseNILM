"""Exact finite-budget error law for every four-entry list, using rational arithmetic.

Offline analysis only. The controller never receives ranks or counts. Probabilities
are over draws of the ideal algorithm, not over meters, households, or devices.
"""
import argparse
from collections import defaultdict
from fractions import Fraction as Q
from functools import cache
from pathlib import Path

import numpy as np

from oracle9 import CASES, candidates, compress, predicate, save
from experiment import read_case

METHODS = {'fixed21': ((21,), True), 'adaptive4': ((4,8,12,21), True),
           'adaptive2': ((2,4,8,12,21), True), 'hold2': ((2,), False),
           'hold7': ((7,), False)}


def signature(a,b,levels):
    """Number of marked addresses by level and exact rank. Ties use address order."""
    if len(a)!=4 or len(b)!=4:
        raise ValueError('Four supported addresses are required')
    ordered = np.argsort(a+b,kind='stable')
    counts = tuple(tuple(int(predicate(a,b,21,f,i).sum()) for i in ordered)
                   for f in levels)
    if any(m<r or m>3 for row in counts for r,m in enumerate(row)):
        raise ArithmeticError('A mark was lost or the incumbent was included')
    return counts,ordered


@cache
def distribution(counts, budget, promote=True):
    """Probability of each final rank from a uniform start, initial check included."""
    if budget<1 or not counts:
        raise ValueError('Empty policy or budget')
    if promote and counts[-1]!=(0,1,2,3):
        raise ValueError('A promoting schedule must finish at exact precision')

    @cache
    def finish(r,l,reset,t):
        # m=1 after a restart. Otherwise 1<m<=sqrt(4) and ceil(m)=2.
        current = tuple(Q(r==j) for j in range(4))
        if not t or not r:
            return current
        answer = [Q(0)]*4
        m = counts[l][r]
        for k in range(1 if reset else 2):
            if k+1>t:
                # The original controller stops on an unaffordable draw.
                answer[r] += 1
                continue
            rem = t-k-1
            # Per marked address. One inversion sends amplitude -1/2 to (3-m)/2.
            p = Q(1 if k==0 else (3-m)**2,4)
            moves = [(p,j,l,True) for j in range(r)]
            lose = (m-r)*p if promote else Q(0)
            if lose:
                moves.append((lose,r,l+1,True))
            moves.append((1-r*p-lose,r,l,False))
            for prob,rank,level,restart in moves:
                if prob:
                    for j,v in enumerate(finish(rank,level,restart,rem)):
                        answer[j] += prob*v
        return tuple(v/(1 if reset else 2) for v in answer)

    result = tuple(sum(v)/4 for v in zip(*(finish(r,0,True,budget-1) for r in range(4))))
    finish.cache_clear()
    if sum(result)!=1 or min(result)<0:
        raise ArithmeticError('Probability mass is not conserved')
    return result


def evaluate(out):
    totals = defaultdict(lambda:[0,0,Q(0),Q(0)])
    detail = []
    for case in sorted(CASES):
        model,pairs,_,_ = read_case(case)
        for x,y,freq in pairs:
            a,b,dst,_ = candidates(model,x,y)
            if len(a)!=4:
                continue
            a,b = compress(a,21),compress(b,21)
            for name,(levels,promote) in METHODS.items():
                sig,order = signature(a,b,levels)
                for factor in (16,20):
                    law = distribution(sig,2*factor,promote)
                    addr = 1-law[0]
                    diff = sum((v for j,v in enumerate(law)
                                if dst[order[j]]!=dst[order[0]]),Q(0))
                    detail.append(dict(case=case,previous=x,current=y,frequency=freq,
                                       policy=name,factor=factor,p_address=float(addr),
                                       p_joint=float(diff),exact_address=str(addr),exact_joint=str(diff)))
                    for key in (case,'all'):
                        z = totals[key,name,factor]
                        z[0] += 1
                        z[1] += freq
                        z[2] += freq*addr
                        z[3] += freq*diff
    summary = []
    for (case,name,factor),(keys,n,a,d) in sorted(totals.items()):
        summary.append(dict(case=case,policy=name,factor=factor,lists=keys,calls=n,
                            expected_address_misses=float(a),expected_joint_changes=float(d),
                            exact_address=str(a),exact_joint=str(d)))
        if case=='all':
            print(name,factor,keys,n,float(a),float(d))
    out.mkdir(parents=True,exist_ok=True)
    save(out/'exact4.csv',summary)
    save(out/'exact4_lists.csv',detail)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('output'))
    evaluate(parser.parse_args().out)
