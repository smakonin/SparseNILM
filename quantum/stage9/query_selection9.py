"""Minimize the number of search calls for a target reduction in the query allowance.

This exploratory calculation is conditional on the observed list sizes.
A call is given factor 21 and charged at unit price, plus one fallback.
No labels, ranks, target words or search errors enter the selection.
"""
import argparse
from collections import Counter
import csv
from fractions import Fraction
import math
from pathlib import Path
import tempfile
from query_target9 import budget, size, totals, write_rows


def gain(n):
    return n-budget(size(n),441)-1 if n>1 else 0


def selection(h):
    """Find the minimum calls and the reproducible version admitting all ties."""
    scan,_,whole,calls,ratio=totals(h,441)
    benefits=Counter()
    for n,w in h.items():
        if gain(n)>0:benefits[gain(n)]+=w
    target=(scan+3)//4
    quarter={n:w for n,w in h.items() if n>1 and gain(n)*4>=n}
    out=dict(baseline=scan,required=target,searches=calls,full_allowance=whole,
        feasible=int(ratio>=Fraction(1,4)),
        local_calls=sum(quarter.values()),local_work=sum(n*w for n,w in quarter.items()),
        local_saved=sum(gain(n)*w for n,w in quarter.items()))
    if not out['feasible']:return out
    above=saved=0
    for d,freq in sorted(benefits.items(),reverse=True):
        if saved+d*freq>=target:break
        above+=freq
        saved+=d*freq
    extra=(target-saved+d-1)//d
    if not 1<=extra<=freq:raise ArithmeticError('Threshold is inconsistent')
    use={n:w for n,w in h.items() if gain(n)>=d}
    units=sum(w*(n-gain(n)) for n,w in use.items())
    direct=scan-sum(n*w for n,w in use.items())
    less=saved+(extra-1)*d
    partial=less+d
    if not less<target<=partial<=scan-direct-units==saved+d*freq:
        raise ArithmeticError('Incorrect boundary')
    out.update(threshold=d,above=above,ties=freq,take=extra,minimum_calls=above+extra,
        saved_one_less=less,saved_minimum=partial,calls=sum(use.values()),scanned=direct,
        quantum_units=units,saved=scan-direct-units,saving_pct=100*(scan-direct-units)/scan)
    return out


def derive(folder):
    with (folder/'list_sizes.csv').open(newline='') as f:rows=list(csv.DictReader(f))
    results=[]
    for g in ('original','blocks','reserved','ampds52','r1hz'):
        for b,col in [('fresh','count'),('cached','distinct')]:
            h=Counter()
            for r in rows:
                if r['group']==g:h[int(r['n'])]+=int(r[col])
            if not h:raise ValueError('Generate list_sizes.csv for all groups first.')
            record=selection(h)
            results.append(dict(group=g,basis=b,**record))
    # Infeasible rows deliberately have empty threshold fields.
    cols=dict.fromkeys((col for row in results for col in row),'')
    write_rows(folder/'selection.csv',[{**cols,**r} for r in results])
    return results[0]


def check_cost(folder,inputs,baseline,dense,run,jobs,choice):
    """Re-evaluate the two policies on the chosen set. Reuse a full width only if unchanged."""
    import numpy as np
    from large_inputs9 import load_group
    from large_law9 import costs,FIELDS
    threshold=choice['threshold']
    results=[]
    for mult,bits in ((128,44),(192,46)):
        for name,f in [('fixed21',20),('adaptive2',21)]:
            hits=distinct=units=0
            total=np.zeros(len(FIELDS))
            for d in (512,1024,2048,4096):
                inputs_d=load_group(inputs,'original',d)
                chosen=inputs_d[:,0,0]-(budget(d,441)+1)>=threshold
                if not np.any(chosen):continue
                b=budget(d,f*f)
                calls=int(inputs_d[chosen,1,0].sum())
                if chosen.all():
                    # A complete width is already available from the two large-list runs.
                    if mult==128:
                        with (baseline/'original'/f'{d}-{name}.csv').open(newline='') as t:
                            source=next(r for r in csv.DictReader(t) if int(r['factor'])==f)
                        if int(source['budget'])!=b or int(source['calls'])!=calls:
                            raise ArithmeticError('Main record has different calls or budget')
                        vector=np.array([float(source[k]) for k in FIELDS])
                    else:
                        path=dense/'original'/f'{d}-{name}.npy'
                        vector=np.load(path,allow_pickle=False)[:,b-1]
                else:
                    v=costs(run,inputs_d[chosen],name,[b],jobs=jobs,
                            period=2*math.ceil(mult*math.sqrt(d)/2),bits=bits)
                    vector=np.array([v[k][0] for k in FIELDS])
                # The alternate complete-width transform includes the known
                # positive alias from each later period for a constant mass.
                alias=2**-24 if chosen.all() and mult==192 else (
                    2**-46 if chosen.all() else 2**-bits)
                if abs(vector[-1]/calls-1/(1-alias))>1e-8:
                    raise ArithmeticError('Mass error')
                total+=vector
                hits+=calls
                distinct+=int(chosen.sum())
                units+=calls*(budget(d,441)+1)
                print(mult,name,d,distinct,hits,flush=True)
            if hits!=choice['calls'] or units!=choice['quantum_units']:
                raise ArithmeticError('Wrong choice of lists')
            record=dict(group='original',basis='fresh',setting=mult,policy=name,
                        factor=f,calls=hits,lists=distinct,**dict(zip(FIELDS,total,strict=True)))
            print(record,flush=True)
            results.append(record)
            write_rows(folder/'selection_errors.csv',results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('output/query_target'))
    p.add_argument('--inputs',type=Path,default=Path('output/large/inputs'))
    p.add_argument('--coefficients',type=Path,default=Path('output/large/coefficients'))
    p.add_argument('--dense',type=Path,default=Path('output/large/dense'))
    p.add_argument('--library',type=Path)
    p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--errors',action='store_true')
    a=p.parse_args()
    rule=derive(a.out)
    print(rule,flush=True)
    if a.errors and rule['feasible']:
        from large_law9 import library,compile_law
        with tempfile.TemporaryDirectory() as tmp:
            fun=library(a.library or compile_law(Path(tmp)/'large_law.so'))
            check_cost(a.out,a.inputs,a.coefficients,a.dense,fun,a.jobs,rule)
