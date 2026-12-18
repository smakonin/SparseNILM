"""Apply the factor-21 screen to all five panels. No searches are simulated here.

Also count a classical running-minimum screen on the same lists. Read the
first target, form a two-bit bound on each remaining candidate, and read
the target only if the bound passes. Resolve ties by original address.
"""
import argparse
from collections import Counter
from fractions import Fraction
from pathlib import Path
import csv

import numpy as np
from large_inputs9 import COHORTS, streams
from oracle9 import compress
from query_target9 import eligible, max_price, totals, write_rows


def reads(a,b):
    """Count full reads and verify that screening returns the same first optimum."""
    if not len(a):return 0
    s=a+b
    # Every strict improvement passes the bound, so the previous minimum
    # is the same for the screened and unscreened versions. This offline
    # counting implementation uses the unscreened prefix as a cross-check.
    previous=np.minimum.accumulate(s[:-1])
    test=(a[1:]>>19)+(b[1:]>>19) <= (previous>>19)
    keep=np.concatenate(([True],test))
    if np.any((s[1:]<previous) & ~test):
        raise ArithmeticError('Lost an improving candidate')
    ix=np.flatnonzero(keep)
    if ix[s[ix].argmin()]!=s.argmin():
        raise ArithmeticError('Classical screening changed the winning address')
    return int(keep.sum())


def collect(evidence,group):
    for name,model,pairs,get_rows in streams(evidence,group):
        hh=Counter()
        for x,y,frequency in pairs:
            row=get_rows(model,x,y)
            n=0 if row is None else len(row[0])
            r=0 if not n else reads(compress(row[0],21),compress(row[1],21))
            hh[n,'fresh','pairs']+=int(frequency)
            hh[n,'fresh','reads']+=r*int(frequency)
            hh[n,'cached','pairs']+=1
            hh[n,'cached','reads']+=r
        yield name,hh


def calculation(group,case,hits,basis):
    h=Counter({n:count for (n,b,k),count in hits.items() if b==basis and k=='pairs'})
    nreads={n:hits[n,basis,'reads'] for n in h}
    scan,direct,quantum,calls,saved=totals(h,441)
    b20=totals(h,400)
    limit=max_price(h)
    if limit is None:raise ArithmeticError('Missing price limit')
    c=sum(max(0,n-1)*w for n,w in h.items())
    qn=[n for n in h if eligible(n,441)]
    cq=sum((n-1)*h[n] for n in qn)
    r=sum(nreads.values())
    rq=sum(nreads[n] for n in qn)
    # Hold the F=21 selection fixed and give both methods the same
    # classical screen on every list not selected. Price a full target
    # at one and solve for the price of a coarse classical check.
    threshold=Fraction(quantum-rq,cq) if cq else None
    quarter=(Fraction(4*(quantum-rq)+r,4*cq-c) if 4*cq>c else None)
    half=Fraction(2*rq+cq-2*quantum,2*r+c)
    return dict(group=group,case=case,basis=basis,decisions=sum(h.values()),max_n=max(h),
                baseline=scan,calls20=b20[3],saving20_pct=100*float(b20[4]),
                calls21=calls,scanned21=direct,quantum_units21=quantum,
                saving21_pct=100*float(saved),double21_pct=100*float(totals(h,441,2)[4]),
                max_price_for_quarter=str(limit),price_for_quarter=float(limit),
                coarse_checks=c,full_reads=r,selected_checks=cq,selected_reads=rq,
                coarse_price_for_parity=float(threshold) if threshold is not None else '',
                coarse_price_for_quarter=float(quarter) if quarter is not None else '',
                saving_at_half_coarse_price_pct=float(100*half))


def evaluate(evidence,out,groups):
    with (evidence/'scaling.csv').open(newline='') as f:
        old={r['case']:r for r in csv.DictReader(f)}
    details=[]
    sizes=[]
    for group in groups:
        combined=Counter()
        for name,hh in collect(evidence,group):
            combined.update(hh)
            for n in sorted({n for n,b,k in hh}):
                sizes.append(dict(group=group,case=name,n=n,count=hh[n,'fresh','pairs'],
                          distinct=hh[n,'cached','pairs'],reads=hh[n,'fresh','reads'],
                          distinct_reads=hh[n,'cached','reads']))
            for basis in ['fresh','cached']:
                row=calculation(group,name,hh,basis)
                if group in ('original','blocks','reserved'):
                    key=name if group=='original' else 'block'+name.split('_',1)[1]
                    prev=old[key]
                    prefix='' if basis=='fresh' else 'cache_'
                    if (int(prev[prefix+'scan'])!=row['baseline'] or
                        int(prev[prefix+'eligible'])!=row['calls20'] or
                        abs(float(prev[prefix+'saved_pct'])-row['saving20_pct'])>1e-10):
                        raise ArithmeticError('Mismatch with factor-20 comparison')
                details.append(row)
        for basis,at in [('fresh',1),('cached',0)]:
            row=calculation(group,'all',combined,basis)
            if row['calls20']!=COHORTS[group][at]:
                raise ArithmeticError('Selection mismatch')
            print(group,basis,row['calls21'],row['saving21_pct'],row['price_for_quarter'],
                  row['full_reads'],row['coarse_price_for_parity'],row['saving_at_half_coarse_price_pct'],flush=True)
            details.append(row)
    write_rows(out/'workloads.csv',details)
    write_rows(out/'list_sizes.csv',sizes)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--evidence',type=Path,default=Path('evidence'))
    ap.add_argument('--out',type=Path,default=Path('output/query_target'))
    ap.add_argument('--groups',nargs='+',choices=COHORTS,default=list(COHORTS))
    args=ap.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    evaluate(args.evidence,args.out,args.groups)
