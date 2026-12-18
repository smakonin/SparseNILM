"""Cross-check each fitted model with the repository's original sparse decoder."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from math import ulp

import numpy as np

from train_household9 import SuperStateHMM,LABELS,ORDER,TRAIN,TEST
from algo_SparseViterbi import disagg_algo
from qsv import SparseModel,read_model
from ambiguity9 import read
from forward9 import rows_for,save,SEEDS,SCHEDULES


def require(test,note):
    if not test:
        raise ArithmeticError(note)


def check_model(task):
    root,meta=task
    block,n=int(meta['block']),int(meta['loads'])
    key=(block,n)
    path=root/meta['file']
    old=SuperStateHMM()
    old._fromdict(read_model(path))
    model=SparseModel(path)
    expected=ORDER if block==4 else LABELS
    require(old.labels==list(expected[:n]),('Order',key))
    data=np.load(root/f'test{block}.npy',allow_pickle=False)
    require(len(data)==TEST+1 and int(meta['test_start'])-int(meta['train_start'])==TRAIN,key)
    t=data[:,0].tolist()
    pairs=Counter(zip(t,t[1:]))
    actions=read(root/'forward.csv')
    fits=[r for r in actions if (int(r['block']),int(r['loads']))==key]
    require(len(fits)==len(SEEDS)*len(SCHEDULES),('Missing seed',key))
    counts=Counter()
    raw_states={}
    details=[]
    for (x,y),frequency in pairs.items():
        prob,sid,_,done,_=disagg_algo(old,[x,y])
        raw_states[x,y]=int(sid)
        z=rows_for(model,x,y)
        live=0 if z is None else len(z[0])
        require(live==done[1],('Live count',key))
        counts['live']+=live*frequency
        if live==0:
            require(sid==0 and prob==0,key)
            counts['absent']+=frequency
            continue
        a,b,dst,v=z
        win=int(np.argmax(v))
        require(prob==v[win] and int(dst[win])==sid,('Classical maximum',key))
        counts['singleton']+=frequency*int(live==1)
        for h in (12,21):
            d=24-h
            # Here we recompute the target and rounding without using codec8.
            full=((a+(1<<(d-1)))//(1<<d))+((b+(1<<(d-1)))//(1<<d))
            j=int(full.argmin())
            if dst[j]!=sid:
                counts[h]+=frequency
                details.append(dict(block=block,loads=n,precision=h,previous=x,current=y,
                    occurrences=frequency,live=live,float_winner=win,integer_winner=j,
                    float_gap_ulps=(prob-float(v[j]))/ulp(prob),
                    integer_gap=int(full[win]-full[j]),float_state=sid,integer_state=int(dst[j])))
            if h==21 and live>=2:
                costs=np.sort(full,kind='stable')
                gap=int(costs[1])-int(costs[0])
                counts['ties']+=frequency*int(gap==0)
                counts['close']+=frequency*int(gap<=2*(1<<19)-2)
                cheap=(((a+4)//8)>>19)+(((b+4)//8)>>19)
                counts['marked']+=frequency*int(np.count_nonzero(cheap<=int(costs[0])//(1<<19))>1)
    for r in fits:
        h=12 if r['policy']=='fixed12' else 21
        require(int(r['encoding'])==counts[h],('Encoding',key,r['policy']))
        require(counts['absent']==int(r['unsupported']) and counts['singleton']==int(r['singletons']),
                ('Support',key))
        require(int(r['runs'])+counts['absent']+counts['singleton']==TEST,('Coverage',key))
        require(0<=int(r['search'])<=int(r['address_misses']),('Search',key))
        require(abs(int(r['search'])-counts[h])<=int(r['joint_changes'])<=int(r['search'])+counts[h],
                ('Net state change',key))
    scale,=[r for r in read(root/'scaling.csv') if (int(r['block']),int(r['loads']))==key]
    require(int(scale['scan'])==counts['live'] and int(scale['distinct'])==len(pairs),('Scan',key))
    a,=[r for r in read(root/'ambiguity.csv') if r['case']==scale['case'] and
        r['padded']=='all' and r['f']=='2']
    for field,tag in [('same_integer','ties'),('close','close'),('marks_at_best','marked')]:
        require(counts[tag]==int(a[field]),('Closeness',key,field))
    ids=[raw_states[x,y] for x,y in zip(t,t[1:])]
    raw_estimate=np.asarray([old.y_estimate(old.detangle_k(i),breakdown=True) for i in ids])
    raw_deltas=np.abs(data[1:,1:n+1]-raw_estimate).sum(axis=0)
    ref=[r for r in read(root/'forward_loads.csv') if r['policy']=='float' and
         (int(r['block']),int(r['loads']))==key]
    require([r['load'] for r in ref]==['all',*old.labels],('Labels',key))
    require(int(ref[0]['absolute_error_dA'])==int(raw_deltas.sum()),('Current errors',key))
    for j,r in enumerate(ref[1:]):
        require(int(r['absolute_error_dA'])==int(raw_deltas[j]),('Current',key,j))
    check=dict(block=block,loads=n,pairs=TEST,distinct=len(pairs),live=counts['live'],
               unsupported=counts['absent'],singles=counts['singleton'],fixed12=counts[12],
               fixed21=counts[21],close=counts['close'],ties=counts['ties'],marks=counts['marked'],
               one_bin=sum(int(k==1) for k in old.Km),classical_abs_dA=int(raw_deltas.sum()))
    print('Checked original decoder',block,n,len(pairs),flush=True)
    return check,details


def run(root,out,jobs):
    tasks=[(root,c) for c in read(root/'forward_manifest.csv')]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows=list(pool.map(check_model,tasks))
    out.mkdir(parents=True,exist_ok=True)
    save(out/'reference.csv',[a for a,b in rows])
    changes=[r for a,b in rows for r in b]
    if changes:
        save(out/'encoding_changes.csv',changes)
    print('Verified',len(rows),'models and',sum(a['pairs'] for a,b in rows),'decisions.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--jobs',type=int,default=1)
    args=parser.parse_args()
    run(args.inputs,args.out,args.jobs)
