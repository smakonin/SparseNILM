"""Post hoc score ambiguity census and blinded finite-budget replay.

The diagnostic observes only the first increase from two bits. It cannot
choose the next address, the schedule, the budget, or the accepted answer.
"""
import argparse,csv,math
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from trials9 import read_case,arrays,SEED,CASES,save
from forward9 import rows_for,SEEDS
from oracle9 import candidates,compress,FIRST,cap
from qsv import SparseModel
from controller import Bank,simulate

def counts(x,y,shift):
    """At each target rank return M, the number marked, and the lower/upper bounds."""
    if shift<1 or len(x)!=len(y) or len(x)<2:raise ValueError('Unsupported list')
    s=x+y
    order=np.argsort(s,kind='stable')
    s=s[order]
    t=s>>shift
    coarse=np.sort((x>>shift)+(y>>shift))
    m=np.searchsorted(coarse,t,side='right')-1
    lower=np.searchsorted(s,((t+1)<<shift)-1,side='right')-1
    upper=np.searchsorted(s,((t+2)<<shift)-2,side='right')-1
    if not ((np.arange(len(x))<=lower).all() and (lower<=m).all() and (m<=upper).all()):
        raise ArithmeticError('Rank envelope')
    return m,lower,upper

def probabilities(m):
    """Uncapped probability of first promotion before the hit or strictly after the hit."""
    r=np.arange(1,len(m),dtype=np.float64)
    b=np.asarray(m[1:],dtype=np.float64)
    if not len(r) or np.any(b<r) or max(m)>=len(m):raise ValueError('Bad mark counts')
    # Each factor r*(M+1)/((r+1)*M) equals 1-(M-r)/((r+1)*M).
    logq=np.log1p(-(b-r)/((r+1)*b)).sum(dtype=np.float64)
    return -math.expm1(logq),math.exp(logq) if m[0]>0 else 0.

def read(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))

def gap_diagnostic(marker,outside,eligible):
    """Cross-tabulate first conflicts with the best-to-second gap and list cost.

    A difference greater than 2*u-2 prevents any losing mark at the optimum.
    It need not prevent a conflict between two suboptimal addresses.
    """
    if marker.shape!=outside.shape or marker.shape!=eligible.shape:
        raise ValueError('Expected one gap and cost indicator per search')
    early=marker==1
    late=marker==2
    if np.any(late & outside):
        raise ArithmeticError('Late conflict beyond the truncation bound')
    return dict(outside=int(outside.sum()),
                before_outside=int((early & outside).sum()),
                eligible=int(eligible.sum()),
                eligible_before=int((eligible & early).sum()),
                eligible_after=int((eligible & late).sum()),
                eligible_outside=int((eligible & outside).sum()),
                eligible_before_outside=int((eligible & early & outside).sum()))

def run(task, *, flat=False):
    evidence,name,block,meta,replay=task
    if block is None:
        model,pairs,_,_=read_case(name)
        append=lambda x,y:candidates(model,x,y)
        settings=range(SEED,SEED+4)
        index=sorted(CASES).index(name)
        ref={int(r['seed']):r for r in read(evidence/'robust_pairs.csv') if r['case']==name and r['policy']=='plus2'}
    else:
        base=evidence/'reserved' if block==3 and not flat else evidence
        model=SparseModel(base/meta['file'])
        data=np.load(base/('test%d.npy'%block),allow_pickle=False)[:,0].tolist()
        pairs=[(x,y,n) for (x,y),n in Counter(zip(data,data[1:])).items()]
        append=lambda x,y:rows_for(model,x,y)
        settings=SEEDS
        index=int(meta['loads'])
        ref={int(r['seed']):r for r in read(base/'forward.csv') if int(r['block'])==block and int(r['loads'])==index and r['policy']=='adaptive2'}
    groups=defaultdict(list)
    stats=defaultdict(Counter)
    for x,y,freq in pairs:
        raw=append(x,y)
        if raw is None or len(raw[0])<=1:continue
        a,b=compress(raw[0],21),compress(raw[1],21)
        n=len(a)
        d=1<<(n-1).bit_length()
        first_two=np.partition(a+b,1)[:2]
        gap=int(first_two[1]-first_two[0])
        groups[d].append((a,b,freq,gap>2*(1<<(21-FIRST[0]))-2,cap(n,20)+1<n))
        for f in FIRST:
            u=1<<(21-f)
            m,lo,hi=counts(a,b,21-f)
            pre,post=probabilities(m)
            pmin=probabilities(lo)[0]
            pmax=probabilities(hi)[0]
            if pmin>pre+1e-10 or pmax<pre-1e-10:raise ArithmeticError('Probability interval')
            for key in ('all',str(d)):
                z=stats[f,key]
                z['lists']+=1
                z['calls']+=freq
                z['same_integer']+=freq*int(gap==0)
                z['close']+=freq*int(gap<=2*u-2)
                z['guaranteed_at_best']+=freq*int(lo[0]>0)
                z['possible_at_best']+=freq*int(hi[0]>0)
                z['marks_at_best']+=freq*int(m[0]>0)
                z['lower']+=freq*pmin
                z['before']+=freq*pre
                z['upper']+=freq*pmax
                z['after']+=freq*post
                z['ever']+=freq*(pre+post)
                z['gap_sum']+=freq*gap
                z['gap_zero_and_spurious']+=freq*int(gap==0 and m[0]>0)
    theory=[dict(case=name,f=f,padded=label,**v) for (f,label),v in sorted(stats.items())]
    audit=[]
    if replay:
        schedule=(*FIRST,21)
        running={s:Counter() for s in settings}
        for d,items in sorted(groups.items()):
            length=512 if block is not None else max(8,524288//d)
            for start in range(0,len(items),length):
                chunk=items[start:start+length]
                a,b,n=arrays([(r[0],r[1]) for r in chunk],d)
                bank=Bank(a,b,n,21,schedule)
                rows=np.repeat(np.arange(len(chunk)),[r[2] for r in chunk])
                best=bank.levels[21].order[rows,0]
                outside=np.array([r[3] for r in chunk],dtype=bool)[rows]
                eligible=np.array([r[4] for r in chunk],dtype=bool)[rows]
                for seed in settings:
                    z=running[seed]
                    marker=np.zeros(len(rows),dtype=np.uint8)
                    def observe(which,incumbent):
                        if marker[which].any():raise ArithmeticError('Already promoted')
                        marker[which]=np.where(incumbent==best[which],2,1)
                    rng=[seed,9,index,d,start] if block is None else [seed,block,index,d,start]
                    result=simulate(bank,schedule,rows,rng,factor=20,observe_conflicts=observe)
                    if not np.array_equal(marker>0,result['switched']):raise ArithmeticError('Missing conflict')
                    z['runs']+=len(rows)
                    for k in ('cx','checks','phases','switched','fine_reads','raises','fallback'):
                        z[k]+=int(result[k].sum())
                    z['before']+=int((marker==1).sum())
                    z['after']+=int((marker==2).sum())
                    z.update(gap_diagnostic(marker,outside,eligible))
                    z['address_misses']+=int((result['chosen']!=best).sum())
        for seed,z in running.items():
            for field in ('runs','cx','checks','phases','switched','fine_reads','raises','fallback'):
                if z[field]!=int(ref[seed][field]):
                    raise ArithmeticError((name,seed,field,z[field],ref[seed][field]))
            if z['switched']!=z['before']+z['after']:raise ArithmeticError('Denominator')
            if z['outside']!=z['runs']-stats[FIRST[0],'all']['close']:
                raise ArithmeticError('Score gap frequency')
            audit.append(dict(case=name,seed=seed,**z))
    print('Checked',name,stats[2,'all']['calls'],len(audit),flush=True)
    return theory,audit

def census(evidence,out,jobs,replay=True):
    tasks=[(evidence,name,None,None,replay) for name in sorted(CASES)]
    for base in (evidence,evidence/'reserved'):
        for m in read(base/'forward_manifest.csv'):
            tasks.append((evidence,'block'+m['block']+'_'+m['loads'],int(m['block']),m,replay))
    with ProcessPoolExecutor(max_workers=jobs) as pool:tables=list(pool.map(run,tasks))
    out.mkdir(exist_ok=True,parents=True)
    save(out/'ambiguity.csv',[r for t,a in tables for r in t])
    if replay:save(out/'timing_of_first_promotion.csv',[r for t,a in tables for r in a])
    summarize(out,replay)

def summarize(folder,replay=True):
    rows=read(folder/'ambiguity.csv')
    other=read(folder/'timing_of_first_promotion.csv') if replay else []
    for group,keep in [('original',('paper','week')),('forward',('block0','block1','block2')),('reserved',('block3',))]:
        sub=[r for r in other if r['case'].startswith(keep)]
        for f in FIRST:
            rs=[r for r in rows if r['case'].startswith(keep) and r['padded']=='all' and int(r['f'])==f]
            total=sum(int(r['calls']) for r in rs)
            print(group,f,total,'at best/early/late/total (%)',*(round(100*sum(float(r[k]) for r in rs)/total,5)
                  for k in ('marks_at_best','before','after','ever')))
        if sub:
            print(group,'replayed runs, early, late, all changes, misses',*(sum(int(r[k]) for r in sub)
                    for k in ('runs','before','after','switched','address_misses')))
            if 'outside' in sub[0]:
                print(group,'outside, early outside, eligible, early eligible, late eligible',
                      *(sum(int(r[k]) for r in sub) for k in
                        ('outside','before_outside','eligible','eligible_before','eligible_after')))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence',type=Path,default=Path('evidence'))
    parser.add_argument('--out',type=Path,default=Path('output'))
    parser.add_argument('--jobs',type=int,default=1)
    parser.add_argument('--theory-only',action='store_true')
    parser.add_argument('--summarize',action='store_true')
    opts=parser.parse_args()
    if opts.summarize:summarize(opts.out,not opts.theory_only)
    else:census(opts.evidence,opts.out,opts.jobs,not opts.theory_only)
