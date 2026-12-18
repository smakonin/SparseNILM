"""Post hoc numerical and budget-grid checks at a second radius and period."""
from pathlib import Path
import argparse
import json
import math
import time

import numpy as np

from large_law9 import library, compile_law, costs, FIELDS, DEFAULT_ROOT
from large_inputs9 import POLICIES, COHORTS, load_group

# Independent of the integer grid. The maximum positive alias for a
# probability is a/(1-a), a=2**-24. For a late miss use the much smaller
# mass which has not yet hit rank zero (at most misses plus padding).
MULTIPLIER=192
BITS=24

def evaluate(run,inputs,out,group,d,policies,jobs,resume):
    data=load_group(inputs,group,d)
    budgets=np.arange(1,math.ceil(80*math.sqrt(d))+1)
    period=2*math.ceil(MULTIPLIER*math.sqrt(d)/2)
    calls=int(data[:,1,0].sum())
    folder=out/group
    folder.mkdir(parents=True,exist_ok=True)
    for key in policies:
        path=folder/f'{d}-{key}.npy'
        if resume and path.is_file():
            if np.load(path,allow_pickle=False).shape!=(len(FIELDS),len(budgets)):
                raise ValueError('Wrong checkpoint length')
            continue
        start=time.perf_counter()
        work=costs(run,data,key,budgets,jobs=jobs,period=period,bits=BITS)
        # Compare to the conserved mass including its known positive alias.
        mass=np.max(abs(work['mass']/calls-1/(1-2.**(-BITS))))
        if mass>1e-7:raise ArithmeticError('Mass check failed')
        tmp=path.with_suffix('.tmp')
        with tmp.open('wb') as h:np.save(h,np.stack(list(work.values())),allow_pickle=False)
        tmp.replace(path)
        print(group,d,key,'mass residual %.2g seconds %.2f'%(mass,time.perf_counter()-start),flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--library',type=Path)
    ap.add_argument('--inputs',type=Path,default=DEFAULT_ROOT/'inputs')
    ap.add_argument('--out',type=Path,default=DEFAULT_ROOT/'dense')
    ap.add_argument('--groups',choices=COHORTS,nargs='+',default=list(COHORTS))
    ap.add_argument('--policies',choices=POLICIES,nargs='+',default=list(POLICIES))
    ap.add_argument('--sizes',type=int,nargs='+')
    ap.add_argument('--jobs',type=int,default=4)
    ap.add_argument('--resume',action='store_true')
    args=ap.parse_args()
    run=library(args.library or compile_law(args.out/'large_law.so'))
    for group in args.groups:
        for d in map(int,json.loads((args.inputs/(group+'.json')).read_text())):
            if not args.sizes or d in args.sizes:
                evaluate(run,args.inputs,args.out,group,d,args.policies,args.jobs,args.resume)

if __name__=='__main__':main()
