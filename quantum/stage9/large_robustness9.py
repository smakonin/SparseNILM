"""Post hoc checks of the large-list budgets.

1. Try every distinct budget vector obtainable by one real factor in [1,80].
   Endpoints are sorted by their exact squared rational value. No interpolation.
2. Repeat the fixed-21 vs adaptive-2 comparison on a common, smaller set
   of lists which would also pass the unit-price test at F=21.
3. Report the sensitivity to assigning a cost to a classical read.
All three checks leave the original frozen-set comparison unchanged.
"""
import argparse
import csv
from fractions import Fraction
import json
import math
from pathlib import Path
import tempfile

import numpy as np
from large_inputs9 import COHORTS, POLICIES, load_group
from large_law9 import DEFAULT_ROOT, FIELDS, compile_law, costs, library
from large_tables9 import save, first_pass


def all_budgets(sizes):
    endpoints={Fraction(1),Fraction(80*80)}
    for d in sizes:
        endpoints.update(Fraction(b*b,d) for b in range(math.isqrt(d),math.isqrt(6400*d)+1)
                         if b*b>=d)
    endpoints=sorted(endpoints)
    # For x=F^2, ceil(sqrt(x*D)) - 1 equals floor(sqrt((x.num*D-1)/x.den)).
    indices={d:np.array([math.isqrt((x.numerator*d-1)//x.denominator) for x in endpoints])
             for d in sizes}
    if len({tuple(v) for v in zip(*indices.values())})!=len(endpoints):
        raise AssertionError('Repeated budget vector')
    return endpoints,indices


def exhaustive(dense,inputs,g):
    sizes=sorted(map(int,json.loads((inputs/(g+'.json')).read_text())))
    endpoints,idx=all_budgets(sizes)
    f20=endpoints.index(Fraction(400))
    result=[]
    work={}
    for name in POLICIES:
        arr=np.zeros((len(FIELDS),len(endpoints)))
        for d in sizes:
            data=np.load(dense/g/f'{d}-{name}.npy',allow_pickle=False)
            arr+=data[:,idx[d]]
        work[name]=arr
    limits=work['fixed21'][:2,f20]
    for name,arr in work.items():
        passes=np.all(arr[:2]<=limits[:,None],axis=0)
        good=first_pass(arr,limits)
        ok=good is not None
        pos=good if ok else len(endpoints)-1
        if ok:
            # The selected cost cannot be larger than any later feasible cost.
            if arr[4,pos]>arr[4,passes].min()*(1+2e-7):
                raise ArithmeticError('Cost ordering')
        ratio=np.max(arr[:2]/limits[:,None],axis=0)
        result.append(dict(group=g,policy=name,configs=len(endpoints),feasible=int(ok),
               lower_squared=str(endpoints[pos-1]) if pos else '',upper_squared=str(endpoints[pos]),
               budgets=' '.join(f'{d}={idx[d][pos]+1}' for d in sizes),
               earlier_min_ratio=ratio[:pos].min() if pos else '',risk_ratio=ratio[pos],
               address=arr[0,pos],joint=arr[1,pos],cx=arr[4,pos],reads=arr[3,pos],
               limit_address=limits[0],limit_joint=limits[1]))
    return result


def frontier(group,grid,rows):
    good={r['policy']:r for r in rows if int(r['feasible'])}
    def cost(key,what):
        return float(good[key][what])
    by_price=sorted(good,key=lambda k:cost(k,'cx'))
    key=by_price[0]
    alt=by_price[1]
    cross,pivot=min(((cost(k,'cx')-cost(key,'cx'))/(cost(key,'reads')-cost(k,'reads')),k)
                     for k in good if cost(k,'reads')<cost(key,'reads'))
    return dict(group=group,grid=grid,best=key,alternative=alt,
                save_fixed_pct=100*(1-cost(key,'cx')/cost('fixed21','cx')),
                save_next_pct=100*(1-cost(key,'cx')/cost(alt,'cx')),
                extra_reads_next_pct=100*(cost(key,'reads')/cost(alt,'reads')-1),
                first_crossover=pivot,cx_per_read=cross)


def narrow(run,inputs,g,jobs):
    """Both policies act on exactly the same n > ceil(21 sqrt D)+1 lists."""
    nlist=calls=0
    names=['fixed21','adaptive2']
    work={k:np.zeros(len(FIELDS)) for k in names}
    for d in sorted(map(int,json.loads((inputs/(g+'.json')).read_text()))):
        data=load_group(inputs,g,d)
        data=data[data[:,0,0]>math.ceil(21*math.sqrt(d))+1]
        if not len(data):continue
        nlist+=len(data)
        calls+=int(data[:,1,0].sum())
        for k,f in zip(names,[20,21],strict=True):
            result=costs(run,data,k,[math.ceil(f*math.sqrt(d))],jobs=jobs,
                         period=2*math.ceil(96*math.sqrt(d)),bits=46)
            work[k]+=np.array([result[field][0] for field in FIELDS])
            print(g,d,len(data),k,flush=True)
    f,a=(work[k] for k in names)
    if not np.allclose([a[-1],f[-1]],calls,rtol=2e-10):
        raise ArithmeticError('Mass error')
    return dict(group=g,lists=nlist,calls=calls,fixed_address=f[0],adaptive_address=a[0],
                fixed_joint=f[1],adaptive_joint=a[1],passed=int(np.all(a[:2]<=f[:2])),
                fixed_cx=f[4],adaptive_cx=a[4],saved_pct=100*(1-a[4]/f[4]),
                fixed_reads=f[3],adaptive_reads=a[3],extra_reads_pct=100*(a[3]/f[3]-1))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--inputs',type=Path,default=DEFAULT_ROOT/'inputs')
    ap.add_argument('--dense',type=Path,default=DEFAULT_ROOT/'dense')
    ap.add_argument('--report',type=Path,default=DEFAULT_ROOT/'report')
    ap.add_argument('--groups',choices=COHORTS,nargs='+',default=list(COHORTS))
    ap.add_argument('--library',type=Path)
    ap.add_argument('--jobs',type=int,default=4)
    ap.add_argument('--skip-narrow',action='store_true')
    args=ap.parse_args()
    with (args.report/'policies.csv').open(newline='') as h:
        policies=list(csv.DictReader(h))
    full=[]
    prices=[]
    for g in args.groups:
        rows=exhaustive(args.dense,args.inputs,g)
        full.extend(rows)
        for grid in ['integer','hundredth','exhaustive']:
            selected=rows if grid=='exhaustive' else [r for r in policies if
                  r['group']==g and r['reference']=='20' and r['grid']==grid]
            if len(selected)!=len(POLICIES):
                raise ArithmeticError('Run large_tables9.py first')
            price=frontier(g,grid,selected)
            print(g,grid,price['best'],price['alternative'],price['save_next_pct'],flush=True)
            prices.append(price)
    save(args.report/'budget_vectors.csv',full)
    save(args.report/'tradeoff.csv',prices)
    if not args.skip_narrow:
        groups=args.groups
        if not groups:return
        with tempfile.TemporaryDirectory() as tmp:
            run=library(args.library or compile_law(Path(tmp)/'large_law.so'))
            save(args.report/'rescreen.csv',[narrow(run,args.inputs,g,args.jobs) for g in groups])


if __name__=='__main__':main()
