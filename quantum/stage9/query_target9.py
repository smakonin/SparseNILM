"""Invert the sparse-scan projection on each 52-day fit.

A post hoc sensitivity analysis. The default run is an exact count using
the Python standard library and saved size histograms. --errors separately
computes conditional finite-budget error probabilities on the newly eligible
lists, which requires NumPy and the local C++17 solver.
"""
import argparse
from collections import Counter,defaultdict
import csv
from fractions import Fraction
from functools import lru_cache
import math
from pathlib import Path
import tempfile

HOMES=('ampds52','r1hz')
TARGET=Fraction(1,4)


def histogram(evidence,group):
    h=Counter()
    with (evidence/'households'/group/'sizes.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            if not row['case'].endswith('_19'):
                h[int(row['n'])]+=int(row['count'])
    if sum(h.values())!=dict(r1hz=50400,ampds52=201600)[group]:
        raise ArithmeticError('Unexpected number of decisions')
    return h


def size(n):
    return 1<<(n-1).bit_length()


@lru_cache(maxsize=None)
def budget(d,f2):
    """ceil(F sqrt(d)) using the exact fraction F squared."""
    if f2<0:raise ValueError('Negative squared factor')
    if f2==0:return 0
    return 1+math.isqrt((f2.numerator*d-1)//f2.denominator)


def eligible(n,f2,price=Fraction(1),setup=0):
    return n>1 and n>setup+price*(budget(size(n),f2)+1)


def totals(h,f2,price=Fraction(1),setup=0):
    """Charge the complete budget plus a possible fallback. Empty and singleton lists bypass search."""
    scan=sum(n*w for n,w in h.items())
    active={n:w for n,w in h.items() if eligible(n,f2,price,setup)}
    calls=sum(active.values())
    quantum=sum((budget(size(n),f2)+1)*w for n,w in active.items())
    direct=scan-sum(n*w for n,w in active.items())
    return scan,direct,quantum,calls,Fraction(scan-direct-setup*calls-price*quantum,scan)


def max_factor(h,target=TARGET,price=Fraction(1),setup=0):
    """Largest shared factor that reaches the target. The higher side of each step fails."""
    if not 0<target<1 or price<=0 or setup<0:raise ValueError('Unsuitable target or cost')
    widths={size(n) for n in h if n>1}
    breaks=sorted({Fraction(k*k,d) for d in widths for k in range(math.ceil(d/price)+1)})
    left,right=0,len(breaks)-1
    if totals(h,breaks[left],price,setup)[4]<target:return None
    while right-left>1:
        mid=(left+right)//2
        if totals(h,breaks[mid],price,setup)[4]>=target:left=mid
        else:right=mid
    if not totals(h,breaks[left],price,setup)[4]>=target>totals(h,breaks[right],price,setup)[4]:
        raise ArithmeticError('Target was not bracketed')
    return breaks[left],breaks[right]


def max_price(h,f2=Fraction(441),target=TARGET,setup=0):
    """Solve the continuous, piecewise-linear work equation exactly."""
    baseline=sum(n*w for n,w in h.items())
    if not 0<target<1 or setup<0:raise ValueError('Unsuitable target or cost')
    slopes=Counter()
    for n,w in h.items():
        if n<=1 or n<=setup:continue
        cost=budget(size(n),f2)+1
        slopes[Fraction(n-setup,cost)]+=w*cost
    value=Fraction(0)
    slope=0
    for breakpoint in sorted(slopes,reverse=True):
        trial=(value-target*baseline)/slope if slope else None
        if trial is not None and trial>=breakpoint:break
        value+=slopes[breakpoint]*breakpoint
        slope+=slopes[breakpoint]
    if not slope or value<target*baseline:return None
    price=Fraction(value-target*baseline,slope)
    if totals(h,f2,price,setup)[4]!=target:raise ArithmeticError('Unmatched price')
    return price


def scenarios(h):
    limit,above=max_factor(h)
    price=max_price(h)
    return {
        'fixed_screen':(Fraction(400),Fraction(1)),
        'matched_budget':(Fraction(441),Fraction(1)),
        'integer_10':(Fraction(100),Fraction(1)),
        'common_10.5':(Fraction(441,4),Fraction(1)),
        'integer_11':(Fraction(121),Fraction(1)),
        'rounded_11.75':(Fraction(2209,16),Fraction(1)),
        'integer_12':(Fraction(144),Fraction(1)),
        'largest_factor':(limit,Fraction(1)),
        'first_lower_saving':(above,Fraction(1)),
        'price_at_21':(Fraction(441),price),
        'half_price_at_21':(Fraction(441),Fraction(1,2)),
    }


def write_rows(path,rows):
    with path.open('w',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def projection(evidence,out):
    rows=[]
    for group in HOMES:
        h=histogram(evidence,group)
        for key,(sq,price) in scenarios(h).items():
            scan,direct,charged,calls,saved=totals(h,sq,price)
            policy=dict(group=group,scenario=key,factor_squared=str(sq),factor=math.sqrt(sq),
                        exact_price=str(price),price=float(price),decisions=sum(h.values()),calls=calls,
                        scanned=direct,quantum_units=charged,baseline=scan,exact_saving=str(saved),
                        saving_pct=float(100*saved))
            rows.append(policy)
            print(group,key,'factor %.9f price %.9f searches %d saving %.8f%%'%
                  (math.sqrt(sq),float(price),calls,float(100*saved)),flush=True)
    write_rows(out/'projection.csv',rows)

def growth(h,multiplier):
    """Scale the sizes of nontrivial lists only. No new keys, homes or scores are inferred."""
    if not isinstance(multiplier,int) or multiplier<1:raise ValueError('Use a positive integer multiplier')
    return Counter({n*multiplier if n>1 else n:w for n,w in h.items()})


def sensitivity(evidence,out):
    levels=[]
    boundaries=[]
    for group in HOMES:
        measured=histogram(evidence,group)
        cached=Counter()
        with (evidence/'households'/group/'sizes.csv').open(newline='') as f:
            for row in csv.DictReader(f):
                if not row['case'].endswith('_19'):
                    cached[int(row['n'])]+=int(row['distinct'])
        for basis,h in [('fresh',measured),('cached',cached)]:
            # A candidate reaching the maximum sets the price above which
            # every list is assigned to the classical scan.
            maxp,nstar=max((Fraction(n,budget(size(n),441)+1),n) for n in h if n>1)
            lim=next(n for n in range(2,65537)
                     if 4*(1+budget(size(n),441))<=3*n)
            for k in (1,2,3,4):
                expanded=growth(h,k)
                for price in [Fraction(1,2),Fraction(1),Fraction(11,10),Fraction(5,4),Fraction(2)]:
                    scan,direct,charged,calls,saved=totals(expanded,441,price)
                    levels.append(dict(group=group,basis=basis,candidate_multiplier=k,factor=21,
                          price=float(price),baseline=scan,scanned=direct,quantum_units=charged,
                          selected=calls,saving_pct=float(saved*100)))
            for setup in [0,1,5,10,20,50]:
                f2,above=max_factor(h,setup=setup)
                p=max_price(h,setup=setup)
                boundaries.append(dict(group=group,basis=basis,setup=setup,factor_squared=str(f2),
                     max_factor=math.sqrt(f2),saving_pct=100*float(totals(h,f2,setup=setup)[4]),
                     next_saving_pct=100*float(totals(h,above,setup=setup)[4]),
                     max_price_at_21=float(p),exact_price=str(p),first_n_at_unit_zero_setup=lim,
                     max_n=max(h),price_at_last_switch_zero_setup=float(maxp),last_n=nstar))
    write_rows(out/'growth.csv',levels)
    write_rows(out/'boundaries.csv',boundaries)


def errors(evidence,out,jobs,run,period_mult,bits):
    import numpy as np
    from large_inputs9 import streams,encode_batch
    from oracle9 import compress
    from large_law9 import costs,FIELDS
    results=[]
    for g in HOMES:
        h=histogram(evidence,g)
        configs=scenarios(h)
        # Each panel is shared by every calculation admitting these lengths.
        @lru_cache(maxsize=None)
        def partition(n):
            return tuple(k for k,(sq,p) in configs.items() if eligible(n,sq,p))
        accumulated=defaultdict(lambda:np.zeros(len(FIELDS)))
        observed=Counter()
        counts=Counter()
        parts=defaultdict(list)
        for model_id,model,pairs,extract in streams(evidence,g):
            for x,y,num in pairs:
                row=extract(model,x,y)
                n=0 if row is None else len(row[0])
                observed[n]+=int(num)
                admitted=partition(n)
                if not admitted:continue
                parts[size(n),admitted].append((compress(row[0],21),compress(row[1],21),row[2],int(num)))
        if observed!=h:raise ArithmeticError('List lengths differ from the published histogram')
        print(g,'model and reading pairs',sum(map(len,parts.values())),'partitions',len(parts),flush=True)
        for (d,admitted),rows in sorted(parts.items()):
            panels=[encode_batch(rows[i:i+64],d) for i in range(0,len(rows),64)]
            data=np.concatenate(panels)
            del panels
            at={key:budget(d,configs[key][0]) for key in admitted}
            common={'fixed21':budget(d,Fraction(400)),'adaptive2':budget(d,Fraction(441))}
            for policy in ('fixed21','adaptive2'):
                horizons=sorted({common[policy],*at.values()})
                v=costs(run,data,policy,horizons,period=2*math.ceil(period_mult*math.sqrt(d)/2),
                        bits=bits,jobs=jobs)
                for k in admitted:
                    for tag,b in [('chosen',at[k]),('reference',common[policy])]:
                        a=np.array([v[field][horizons.index(b)] for field in FIELDS])
                        accumulated[k,policy,tag]+=a
            for k in admitted:counts[k]+=len(data)
            print(g,d,len(data),'lists',sum(r[3] for r in rows),'searches',flush=True)
            del data
        for key,(sq,price) in configs.items():
            scan,direct,charged,calls,saved=totals(h,sq,price)
            fixed=accumulated[key,'fixed21','reference']
            adaptive=accumulated[key,'adaptive2','reference']
            if calls==0:continue
            for policy in ('fixed21','adaptive2'):
                a=accumulated[key,policy,'chosen']
                for row in (fixed,adaptive,a):
                    if (abs(row[-1]-calls)>1e-9*calls or row[1]<0 or row[1]>row[0]+1e-10
                        or row[0]>calls or not np.all(np.isfinite(row))):
                        raise ArithmeticError((key,g,policy,'Unstable probabilities'))
                result=dict(group=g,scenario=key,policy=policy,lists=counts[key],calls=calls,
                        factor=math.sqrt(sq),price=float(price),saving_pct=float(100*saved),
                        address=a[0],joint=a[1],state_per_million=1e6*a[1]/calls,
                        state_per_million_all=1e6*a[1]/sum(h.values()),cx=a[4],reads=a[3],
                        fixed20_address=fixed[0],fixed20_joint=fixed[1],adaptive21_address=adaptive[0],
                        adaptive21_joint=adaptive[1],meets_limits=int(np.all(a[:2]<=fixed[:2])),
                        adaptive21_meets=int(np.all(adaptive[:2]<=fixed[:2])),
                        ratio_address=a[0]/fixed[0],ratio_joint=a[1]/fixed[1])
                results.append(result)
                if policy=='adaptive2':
                    print(g,key,'expected misses %.7g state %.7g allowed %.7g and %.7g'%
                          (a[0],a[1],fixed[0],fixed[1]),flush=True)
        write_rows(out/'errors.csv',results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evidence',type=Path,default=Path('evidence'))
    p.add_argument('--out',type=Path,default=Path('output/query_target'))
    p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--errors',action='store_true')
    p.add_argument('--library',type=Path)
    p.add_argument('--period-mult',type=int,default=128)
    p.add_argument('--bits',type=int,default=44)
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    projection(args.evidence,args.out)
    sensitivity(args.evidence,args.out)
    if args.errors:
        from large_law9 import library,compile_law
        with tempfile.TemporaryDirectory() as tmp:
            run=library(args.library or compile_law(Path(tmp)/'large_law.so'))
            errors(args.evidence,args.out,args.jobs,run,args.period_mult,args.bits)
