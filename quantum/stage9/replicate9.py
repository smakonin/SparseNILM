"""Reproduce the independent R1Hz week or the 52-day AMPds fits offline."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import shutil
import numpy as np

from ambiguity9 import read,run as census
from forward9 import evaluate,save,SEEDS,SCHEDULES
from qsv import SparseModel
from r1hz_minutes import COUNTS,TRAIN,TEST
from scaling9 import count,projection

TRACE=('cx','fine_reads','address_misses','search','joint_changes','encoding','switched')
TRACE_POLICIES=('fixed21','adaptive2','hold7')


def evaluate_one(args):
    folder,meta,record=args
    tr={} if record else None
    misses=[]
    summary,metrics,guards=evaluate((folder,meta),trace=tr,count_addresses=True,misses=misses)
    if len(misses)!=sum(row['address_misses'] for row in summary):
        raise ArithmeticError('Missed address accounting')
    if record:
        for row in summary:
            if row['policy'] not in TRACE_POLICIES:
                continue
            trace=tr[int(row['seed']),row['policy']]
            for j,k in enumerate(TRACE):
                if int(trace[:,j].sum())!=row[k]:
                    raise ArithmeticError(('Chronological trace',k))
    return summary,metrics,guards,misses,tr


def omit(trace,span=1440):
    """Remove a window and all pairs touching it. The preceding context is retained."""
    n=len(trace)
    if not 0<span<n:
        raise ValueError('Need a nonempty proper window')
    cs=np.zeros((n+1,trace.shape[1]),np.int64)
    np.cumsum(trace,axis=0,out=cs[1:])
    start=np.arange(n-span+1)
    return cs[-1]-cs[np.minimum(start+span+1,n)]+cs[start]


def omissions(results,out):
    total=defaultdict(lambda:np.zeros((TEST,len(TRACE)),np.int64))
    for *_,tr in results:
        for (_,name),a in tr.items():
            total[name]+=a
    if set(total)!=set(TRACE_POLICIES):
        raise ArithmeticError('Policy traces')
    keep={k:omit(v) for k,v in total.items()}
    rows=[]
    for start in range(TEST-1440+1):
        rec=dict(start_minute=start,end_minute_exclusive=start+1440,
                 retained_pairs_per_fit=TEST-1440-int(start+1440<TEST))
        for name in TRACE_POLICIES:
            rec.update({name+'_'+key:int(k) for key,k in zip(TRACE,keep[name][start],strict=True)})
        for p in ('fixed21','hold7'):
            rec['saved_vs_'+p]=100*(1-rec['adaptive2_cx']/rec[p+'_cx'])
        rows.append(rec)
    save(out/'omissions.csv',rows)


def diagnose(args):
    folder,meta=args
    block,n=int(meta['block']),int(meta['loads'])
    name=('r1hz' if block==4 else 'amp52b'+str(block))+'_'+str(n)
    model=SparseModel(folder/meta['file'])
    data=np.load(folder/f'test{block}.npy',allow_pickle=False)[:,0].tolist()
    freqs=Counter(zip(data,data[1:]))
    hist=Counter()
    cache=Counter()
    for (x,y),w in freqs.items():
        v=count(model,x,y)
        hist[v]+=w
        cache[v]+=1
    trial=projection(hist)
    distinct=projection(cache)
    if sum(hist.values())!=TEST:
        raise ArithmeticError('Coverage')
    scale=dict(case=name,block=block,loads=n,states=len(model.states),
               decisions=sum(hist.values()),distinct=sum(cache.values()),
               largest=max(hist),mean=trial['scan']/sum(hist.values()),
               median=float(np.median(np.repeat(list(hist),list(hist.values())))),
               **trial,**{'cache_'+k:v for k,v in distinct.items()},
               double_pct=projection(hist,2)['saved_pct'],
               double_cache_pct=projection(cache,2)['saved_pct'],
               half_setup_pct=projection(hist,1,.5)['saved_pct'])
    binned=[dict(case=name,n=v,count=hist[v],distinct=cache[v]) for v in sorted(hist)]
    theory,check=census((folder,name,block,meta,True),flat=True)
    for row in check:
        if (row['eligible']!=trial['eligible'] or
                row['runs']!=TEST-hist[0]-hist[1]):
            raise ArithmeticError(('Replay coverage',name))
    return [scale],binned,theory,check


def run(inputs,out,jobs):
    cases=read(inputs/'forward_manifest.csv')
    ids=[(int(r['block']),int(r['loads'])) for r in cases]
    home=ids==[(4,n) for n in COUNTS]
    if not home and ids!=[(b,n) for b in range(4) for n in (*COUNTS,19)]:
        raise ValueError('Need either the five R1Hz models or all 24 AMPds controls')
    for row in cases:
        if int(row['test_end_exclusive'])-int(row['test_start'])!=TEST or (
                int(row['test_start'])!=int(row['train_end_exclusive']) or
                int(row['train_end_exclusive'])-int(row['train_start'])!=TRAIN):
            raise ValueError('Unexpected split')
    out.mkdir(exist_ok=True,parents=True)
    if inputs.resolve()!=out.resolve():
        files=['forward_manifest.csv',*[c['file'] for c in cases],
               *[f'test{b}.npy' for b in sorted({k for k,n in ids})]]
        if home:
            files.append('provenance.json')
        for f in files:
            shutil.copyfile(inputs/f,out/f)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        results=list(pool.map(evaluate_one,[(out,c,home) for c in cases]))
        if any(len(r[0])!=len(SEEDS)*len(SCHEDULES) for r in results):
            raise ArithmeticError('Missing simulations')
        for col,name in enumerate(('forward','forward_loads','guard')):
            save(out/(name+'.csv'),[row for r in results for row in r[col]])
        misses=[row for r in results for row in r[3]]
        if misses:
            save(out/'address_misses.csv',misses)
        if home:
            omissions(results,out)
        audits=list(pool.map(diagnose,[(out,c) for c in cases]))
        for col,name in enumerate(('scaling','sizes','ambiguity','timing_of_first_promotion')):
            save(out/(name+'.csv'),[row for r in audits for row in r[col]])
    print(len(cases),'models verified',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--jobs',type=int,default=1)
    args=parser.parse_args()
    run(args.inputs,args.out,args.jobs)
