"""Post hoc upper bounds on ideal query work, with identical pair caching policies."""
import argparse
from collections import Counter
import csv
import math
from pathlib import Path
import numpy as np
from oracle9 import cap,CASES,save
from experiment import read_case
from qsv import SparseModel

def read(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))

def ceiling(n):
    # Budget includes the initial check. Allow a single extra fallback.
    return cap(int(n),20)+1 if n>1 else n

def projection(counts,r=1,setup=0.):
    if r<=0 or not 0<=setup<=1:raise ValueError('Invalid prices')
    scan=hybrid=selected=search_budget=classical=0
    for n,w in counts.items():
        if n<0 or w<0:raise ValueError('Negative count')
        scan+=w*n
        cost=setup*n+r*ceiling(n)
        if n>1 and cost<n:
            selected+=w
            search_budget+=w*ceiling(n)
            hybrid+=w*cost
        else:
            classical+=w*n
            hybrid+=w*n
    return dict(scan=scan,charged=hybrid,eligible=selected,search_budget=search_budget,
                classical=classical,saved_pct=100*(1-hybrid/scan) if scan else 0.)

def count(model,x,y):
    if x not in model.left or y not in model.edges:return 0
    return int(np.count_nonzero(model.score(x,y)[1]>0))

def calculate(evidence,fan_in):
    data=[]
    for case in sorted(CASES):
        model,pairs,_,_=read_case(case)
        data.append((case,len(model.states),[(count(model,x,y),m) for x,y,m in pairs]))
    for base in [evidence,evidence/'reserved']:
        for meta in read(base/'forward_manifest.csv'):
            model=SparseModel(base/meta['file'])
            vals=np.load(base/('test'+meta['block']+'.npy'),allow_pickle=False)[:,0].tolist()
            pairs=Counter(zip(vals,vals[1:]))
            name='block'+meta['block']+'_'+meta['loads']
            data.append((name,len(model.states),[(count(model,x,y),w) for (x,y),w in pairs.items()]))
    ref={d['case']:d for d in read(evidence/'classical.csv')}
    out=[]
    for case,states,lists in data:
        counts=Counter()
        unique=Counter()
        for n,freq in lists:
            counts[n]+=freq
            unique[n]+=1
        work=projection(counts)
        saved=projection(unique)
        if case in ref:
            actual=[int(ref[case][k]) for k in ['scan_scores','cached_scores','pairs','keys']]
            if actual!=[work['scan'],saved['scan'],sum(counts.values()),sum(unique.values())]:
                raise ArithmeticError(case)
        out.append(dict(case=case,states=states,decisions=sum(counts.values()),distinct=sum(unique.values()),
                        largest=max(counts),mean=work['scan']/sum(counts.values()),**work,
                        **{'cache_'+k:v for k,v in saved.items()},
                        double_pct=projection(counts,2)['saved_pct'],
                        double_cache_pct=projection(unique,2)['saved_pct'],
                        half_setup_pct=projection(counts,1,.5)['saved_pct']))
    if fan_in:
        for case in sorted(CASES):
            hist=Counter()
            for row in read(fan_in/(case+'_fan_in.csv')):
                if row['case']!=case:raise ValueError(case)
                hist[int(row['predecessors'])]+=int(row['calls'])
            s=next(r for r in out if r['case']==case)
            s.update(interior_decisions=sum(hist.values()),interior_max=max(hist),
                     interior_switched=projection(hist)['eligible'])
        for r in out:
            for k in ['interior_decisions','interior_max','interior_switched']:r.setdefault(k,'')
    return out

def summarize(rows):
    for name in ('paper','week','original','forward','reserved'):
        keep={'paper':('paper',),'week':('week',),'original':('paper','week'),
              'forward':('block0','block1','block2'),'reserved':('block3',)}[name]
        group=[r for r in rows if r['case'].startswith(keep)]
        totals=lambda key:sum(r[key] for r in group)
        raw,cache=totals('scan'),totals('cache_scan')
        weighted=lambda key,base:sum(r[key]*r[base] for r in group)/totals(base)
        print(name,totals('decisions'),totals('eligible'),raw,int(totals('charged')),cache,int(totals('cache_charged')),
              *(round(x,4) for x in [100*(1-totals('charged')/raw),100*(1-totals('cache_charged')/cache),
                                     weighted('double_pct','scan'),weighted('double_cache_pct','cache_scan')]))
    for r in rows[:10]:
        print(r['case'],r['states'],round(r['mean'],3),r['largest'],r['eligible'],r.get('interior_max',''),
              *(round(r[k],4) for k in ('saved_pct','cache_saved_pct','double_pct','double_cache_pct')))
    if 'interior_decisions' in rows[0]:
        print('interior',sum(r['interior_decisions'] for r in rows[:10]),max(r['interior_max'] for r in rows[:10]),
              sum(r['interior_switched'] for r in rows[:10]))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence',type=Path,default=Path('evidence'))
    parser.add_argument('--fan-in',type=Path)
    parser.add_argument('--out',type=Path,default=Path('output'))
    opt=parser.parse_args()
    data=calculate(opt.evidence,opt.fan_in)
    opt.out.mkdir(exist_ok=True,parents=True)
    save(opt.out/'scaling.csv',data)
    summarize(data)
