"""Evaluate finite-budget distributions by coefficients of discounted generating functions.

Coefficients are computed numerically, not in exact rational arithmetic. For
a nonnegative sequence x, the inverse transform returns x[t] plus
sum(alias**j*x[t+j*period], j>=1). See LARGE_LISTS.md for bounds and checks.
"""
import argparse
import ctypes as ct
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from large_inputs9 import COHORTS, PLANES, WIDTHS, STATIC, POLICIES, load_group

FIELDS=('address','joint','phases','reads','cx','checks','fallback','mass')
RESPONSES=('raise','hold','reset')
HERE=Path(__file__).resolve().parent
DEFAULT_ROOT=Path('output/large')

def compile_law(destination,compiler=None):
    destination=Path(destination).resolve()
    destination.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run([compiler or os.environ.get('CXX','c++'),'-std=c++17','-O3','-fPIC',
                    '-shared','-pthread',str(HERE/'large_law.cpp'),'-o',str(destination)],check=True)
    return destination

def library(path):
    run=ct.CDLL(str(Path(path).resolve())).finite_law
    i,p=ct.c_int,ct.c_void_p
    run.argtypes=(i,i,i,p,p,i,i,i,p,p,i)
    run.restype=i
    return run

def transform(run,data,policy,z,jobs=1):
    levels,response=POLICIES[policy]
    ids=np.array([STATIC+2*WIDTHS.index(f) for f in levels],np.int32)
    if data.dtype!=np.int32 or data.ndim!=3 or data.shape[1]!=PLANES or not data.flags.c_contiguous:
        raise ValueError('Expected a contiguous native input panel')
    z=np.ascontiguousarray(z,dtype=np.complex128)
    if z.ndim!=1 or not len(z) or not np.all(np.abs(z)<1):
        raise ValueError('Use nodes strictly inside the unit circle')
    if not 1<=jobs<=128:
        raise ValueError('Invalid thread count')
    d=data.shape[-1]-1
    result=np.empty((len(z),len(FIELDS)),np.complex128)
    err=run(d,len(data),PLANES,data.ctypes.data,ids.ctypes.data,len(ids),RESPONSES.index(response),
            len(z),z.ctypes.data,result.ctypes.data,jobs)
    if err or not np.isfinite(result).all():raise ArithmeticError(('Kernel failed',err))
    return result

def costs(run,data,policy,budgets,*,jobs=1,period=None,bits=46):
    """The budget pays one unit for initialization. Coefficient B-1 gives its result."""
    budgets=np.array(budgets,np.int64)
    period=int(period or 4*max(64,int(budgets.max())))
    if period%2:period+=1
    if not 1<=budgets.min()<=budgets.max()<=period:raise ValueError('Invalid budget')
    lograd=-math.log(2)*bits/period
    z=np.exp(lograd-2j*np.pi*np.arange(period//2+1)/period)
    z[-1]=z[-1].real
    work=transform(run,data,policy,z,jobs)
    calls=int(data[:,1,0].sum())
    if np.max(np.abs(work[:,-1]-calls))>1e-10*calls:
        raise ArithmeticError('Transform does not conserve mass')
    # The transfer function contains increments. Cumulative costs and
    # incumbent indicators require the factor 1/(1-z) for every field.
    raw=np.fft.irfft(work/(1-z[:,None]),n=period,axis=0)
    result=raw[budgets-1]*np.exp(-lograd*(budgets-1))[:,None]
    return dict(zip(FIELDS,result.T,strict=True))

def calculate(run,inputs,out,group,d,policies,factors,jobs,period_mult,bits,*,resume=False):
    data=load_group(inputs,group,d)
    budgets=[math.ceil(f*math.sqrt(d)) for f in factors]
    period=2*math.ceil(period_mult*math.sqrt(d)/2)
    calls=int(data[:,1,0].sum())
    out=out/group
    out.mkdir(parents=True,exist_ok=True)
    for key in policies:
        start=time.perf_counter()
        path=out/f'{d}-{key}.csv'
        if resume and path.is_file():
            rows=list(csv.DictReader(path.open()))
            if ([int(r['factor']) for r in rows]!=list(factors)
                or any(int(r['period'])!=period or int(r['bits'])!=bits or int(r['calls'])!=calls
                       or int(r['lists'])!=len(data) or r['policy']!=key for r in rows)):
                raise ValueError('Output from a different run')
            continue
        work=costs(run,data,key,budgets,jobs=jobs,period=period,bits=bits)
        norm=float(np.max(np.abs(work['mass']/calls-1)))
        if norm>1e-6:raise ArithmeticError(('Unstable inversion',group,d,key,norm))
        tmp=path.with_suffix('.tmp')
        with tmp.open('w',newline='') as h:
            writer=csv.writer(h)
            writer.writerow(('group','d','policy','lists','calls','factor','budget','period','bits',*FIELDS))
            for j,(f,b) in enumerate(zip(factors,budgets,strict=True)):
                writer.writerow([group,d,key,len(data),calls,f,b,period,bits,*[v[j] for v in work.values()]])
        tmp.replace(path)
        at=factors.index(20) if 20 in factors else -1
        print(group,d,key,'F',factors[at],'miss %.8g state %.8g CX %.8g mass error %.2g seconds %.2f' %
              (work['address'][at],work['joint'][at],work['cx'][at],norm,time.perf_counter()-start),flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--inputs',type=Path,default=DEFAULT_ROOT/'inputs')
    ap.add_argument('--out',type=Path,default=DEFAULT_ROOT/'coefficients')
    ap.add_argument('--library',type=Path,help='Previously built C++17 library. Otherwise build in the output directory.')
    ap.add_argument('--groups',choices=COHORTS,nargs='+',default=list(COHORTS))
    ap.add_argument('--policies',choices=POLICIES,nargs='+',default=list(POLICIES))
    ap.add_argument('--sizes',nargs='+',type=int)
    ap.add_argument('--max-factor',type=int,default=80)
    ap.add_argument('--period-mult',type=float,default=320)
    ap.add_argument('--bits',type=float,default=46)
    ap.add_argument('--jobs',type=int,default=4)
    ap.add_argument('--resume',action='store_true')
    args=ap.parse_args()
    path=args.library or compile_law(args.out/'large_law.so')
    run=library(path)
    factors=list(range(1,args.max_factor+1))
    for group in args.groups:
        for d in map(int,json.loads((args.inputs/(group+'.json')).read_text())):
            if not args.sizes or d in args.sizes:
                calculate(run,args.inputs,args.out,group,d,args.policies,factors,args.jobs,
                          args.period_mult,args.bits,resume=args.resume)

if __name__=='__main__': main()
