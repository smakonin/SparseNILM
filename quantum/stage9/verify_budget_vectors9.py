"""Re-evaluate all attainable budgets for the specified model groups.

This reruns the transforms for every policy with the primary radius and
period and recovers all budget coefficients, including the ones between
integer factors. Check selections against the smaller transform, and
compare the lower end of the frontier. No external data or processor.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import tempfile

import numpy as np
from large_inputs9 import load_group,POLICIES,COHORTS
from large_law9 import FIELDS,DEFAULT_ROOT,library,compile_law,costs
from large_tables9 import save
from large_robustness9 import exhaustive


def verify(run,inputs,report,dest,groups,jobs):
    with (report/'budget_vectors.csv').open(newline='') as h:
        recorded={(r['group'],r['policy']):r for r in csv.DictReader(h)}
    results=[]
    for group in groups:
        folder=dest/group
        folder.mkdir(parents=True,exist_ok=True)
        for d in sorted(map(int,json.loads((inputs/(group+'.json')).read_text()))):
            data=load_group(inputs,group,d)
            budgets=np.arange(1,math.ceil(80*math.sqrt(d))+1)
            for name in POLICIES:
                work=costs(run,data,name,budgets,jobs=jobs,period=2*math.ceil(160*math.sqrt(d)),bits=46)
                np.save(folder/(f'{d}-{name}.npy'),np.stack([work[k] for k in FIELDS]),allow_pickle=False)
                print(group,d,name,flush=True)
        for row in exhaustive(dest,inputs,group):
            key=row['policy']
            reference=recorded[group,key]
            for field in ('configs','feasible','budgets','upper_squared','lower_squared'):
                if str(row[field])!=reference[field]:raise ArithmeticError((group,key,field,'Different selection'))
            gap=abs(float(reference['risk_ratio'])-row['risk_ratio'])
            before=abs(float(reference['earlier_min_ratio'])-row['earlier_min_ratio'])
            margin=min(abs(row['risk_ratio']-1),row['earlier_min_ratio']-1) if key!='fixed21' else row['earlier_min_ratio']-1
            dc=abs(float(reference['cx'])/row['cx']-1)
            dr=abs(float(reference['reads'])/row['reads']-1)
            if margin<=max(gap,before) or max(dc,dr)>2e-5:
                raise ArithmeticError((group,key,'Unstable decision',margin,gap,before,dc,dr))
            results.append(dict(group=group,policy=key,configs=row['configs'],budgets=row['budgets'],
                feasible=row['feasible'],threshold_margin=margin,ratio_change=gap,
                earlier_change=before,rel_cx=dc,rel_reads=dr))
    save(report/'vector_stability.csv',results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,default=DEFAULT_ROOT/'inputs')
    p.add_argument('--report',type=Path,default=DEFAULT_ROOT/'report')
    p.add_argument('--library',type=Path)
    p.add_argument('--groups',nargs='+',choices=COHORTS,default=list(COHORTS))
    p.add_argument('--jobs',type=int,default=4)
    args=p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        lib=library(args.library or compile_law(Path(tmp)/'large_law.so'))
        verify(lib,args.inputs,args.report,Path(tmp),args.groups,args.jobs)
