"""Independent finite-horizon checks. Only NumPy and a C++17 compiler are needed.

Small checks use address amplitudes directly and branch on each measured
address. For larger examples use causal real convolutions and account for
an unaffordable draw explicitly. No complex transforms enter either check.
"""
import argparse
import csv
from fractions import Fraction
from functools import lru_cache
import math
from pathlib import Path
import tempfile

import numpy as np

from large_inputs9 import encode_batch, load_group, STATIC, WIDTHS
from large_law9 import FIELDS, POLICIES, compile_law, costs, library, DEFAULT_ROOT
from matched4 import materialize
from oracle9 import make_phase, phase_stats, predicate, ladder_cx

def growth_sizes(d):
    step=1.
    sizes=[]
    while True:
        sizes.append(math.ceil(step))
        if step>=math.sqrt(d):return sizes
        step=min(math.sqrt(d),step*1.2)

def direct(a,b,dst,policy,max_budget):
    """Enumerate original addresses. No rank grouping or use of analytic hit probabilities."""
    n=len(a)
    d=1<<(n-1).bit_length()
    levels,behavior=POLICIES[policy]
    sizes=growth_sizes(d)
    score=a+b
    best=int(np.argmin(score))
    @lru_cache(None)
    def transitions(old,l,k):
        width=levels[l]
        good=predicate(a,b,21,width,old)
        amps=np.full(d,d**-.5)
        for _ in range(k):
            amps[good]*=-1
            amps=2*amps.mean()-amps
        _,c=make_phase(a,b,21,width,old)
        unit=phase_stats(c)['cx_equivalent']+ladder_cx(d.bit_length()-1)
        return np.square(amps),good,k*unit
    @lru_cache(None)
    def walk(old,l,h,t):
        out=np.zeros(len(FIELDS))
        m=sizes[h]
        for k in range(m):
            if k>=t:
                pad=old>=n
                winner=0 if pad else old
                out+=np.array((winner!=best,dst[winner]!=dst[best],0,pad,0,pad,pad,1),float)/m
                continue
            prob,good,cost=transitions(old,l,k)
            out+=np.array((0,0,k,0,cost,1,0,0))/m
            for j,p in enumerate(prob):
                if not p:continue
                valid=j<n
                if valid and old!=j:out[3]+=p/m
                if valid and (old>=n or (score[j],j)<(score[old],old)):
                    move=(j,l,0)
                elif good[j] and behavior!='hold':
                    move=(old,l+int(behavior=='raise'),0)
                else:
                    move=(old,l,min(len(sizes)-1,h+1))
                out+=p/m*walk(*move,t-k-1)
        return out
    result=np.array([sum(walk(i,0,0,t) for i in range(d))/d for t in range(max_budget)])
    result[:,3]+=n/d
    result[:,5]+=1
    return dict(zip(FIELDS,result.T,strict=True))

def real_law(panel,key,budgets):
    """Positive time-domain recurrence on one list, accounting for every stop history.

    Compute the cost-indexed arrivals of ordinary failures by growth stage.
    The final stage loops. Sum resets by truncated geometric series. Count
    terminating histories directly so that a nearly certain hit is never
    subtracted from one to obtain an error probability.
    """
    levels,kind=POLICIES[key]
    n,w,fallback=map(int,panel[:3,0])
    d=panel.shape[-1]-1
    indices=np.asarray(budgets,dtype=int)-1
    B=max(budgets)
    sizes=growth_sizes(d)
    def mul(u,v):return np.convolve(u,v)[:B]
    def repeated(entry,again):
        # (1+x)(1+x^2)(1+x^4)...; no exit has zero cost.
        ans=np.zeros(B)
        ans[:len(entry)]=entry
        p=again
        order=1
        while order<B and p.any():
            ans+=mul(ans,p)
            p=mul(p,p)
            order*=2
        return ans
    @lru_cache(256)
    def event(m,exits):
        # Direct signed amplitudes for a member of each class.
        x=y=1/math.sqrt(d)
        marked=[]
        unmarked=[]
        for _ in range(sizes[-1]):
            marked.append(x*x if m else 0.)
            unmarked.append(y*y)
            mean=((d-m)*y-m*x)/d
            x,y=2*mean+x,2*mean-y
        hit,untouched,phase,check,stop=np.zeros((5,B))
        entry=np.ones(1)
        for h,kmax in enumerate(sizes):
            # K possibilities for k. The kernel offset is k+1 work units.
            mark=np.r_[0.,marked[:kmax]]/kmax
            unmark=np.r_[0.,unmarked[:kmax]]/kmax
            again=(m-exits)*mark+(d-m)*unmark
            if h==len(sizes)-1:entry=repeated(entry,again)
            def add(acc,terms):
                inc=mul(entry,terms)
                acc[:len(inc)]+=inc
            add(hit,mark)
            add(untouched,unmark)
            add(phase,np.r_[0.,np.arange(kmax)]/kmax)
            add(check,np.r_[0.,np.ones(kmax)]/kmax)
            add(stop,np.arange(kmax,0,-1)/kmax)
            entry=mul(entry,again)
        return hit,stop,np.cumsum(phase),np.cumsum(check),np.cumsum(m*hit+(n-1-m)*untouched)
    def at(u,v):
        return np.array([np.dot(u[:t+1],v[t::-1]) for t in indices])
    totals=np.zeros((len(FIELDS),len(budgets)))
    totals[3]+=n/d
    totals[5]+=1
    lower=np.zeros((len(levels),B))
    lower[0,0]=1/d
    for r in range(n-1+int(n<d),-1,-1):
        pad=r==n
        advance=0.
        for l,f in enumerate(levels):
            if pad and l:break
            j=STATIC+2*WIDTHS.index(f)
            m=int(panel[j,r])
            arrivals=(np.r_[(d-n)/d,np.zeros(B-1)] if pad else lower[l]+advance)
            hit,finish,phase,check,reads=event(m,r if kind=='hold' else m)
            if kind=='reset' and m>r:arrivals=repeated(arrivals,(m-r)*hit)
            to_better=mul(arrivals,hit)
            lower[l]+=to_better
            advance=(m-r)*to_better if kind=='raise' else 0.
            terminal=at(arrivals,finish)
            if (fallback if pad else r)!=0:totals[0]+=terminal
            if panel[3,r]:totals[1]+=terminal
            totals[7]+=terminal
            ph=at(arrivals,phase)
            totals[2]+=ph
            totals[4]+=ph*int(panel[j+1,r])
            totals[5]+=at(arrivals,check)
            if pad:
                totals[6]+=terminal
                totals[3]+=terminal+n*np.cumsum(to_better)[indices]
                totals[5]+=terminal
            else:
                totals[3]+=at(arrivals,reads)
    event.cache_clear()
    return dict(zip(FIELDS,w*totals,strict=True))

def test_four(run,evidence,out=None):
    inputs,_=materialize()
    dat=encode_batch(inputs,4)
    with (evidence/'matched4_curve.csv').open(newline='') as h:
        reference=list(csv.DictReader(h))
    count=0
    audit=[]
    frequency=int(dat[:,1,0].sum())
    if frequency!=22683:raise ArithmeticError('Wrong occurrence count')
    for key in POLICIES:
        rows=[r for r in reference if r['policy']==key]
        work=costs(run,dat,key,[int(r['budget']) for r in rows],period=2048,bits=51)
        for col in ['address','joint','phases','reads','cx']:
            ref=np.array([float(Fraction(r['exact_'+col])) for r in rows])
            delta=np.abs(work[col]-ref)
            # The first two budget units admit no phase call. A nonzero
            # numerical coefficient here is the transform tail plus roundoff.
            nonzero=ref>0
            audit.append(dict(policy=key,field=col,budgets=len(rows),
                 max_abs_per_pass=np.max(delta),max_abs_per_occurrence=np.max(delta)/frequency,
                 max_abs_for_zero=np.max(delta[~nonzero],initial=0),
                 max_rel_nonzero=np.max(delta[nonzero]/ref[nonzero],initial=0),
                 max_scaled=np.max(delta/(1+np.abs(ref)))))
            np.testing.assert_allclose(work[col],ref,rtol=2e-10,atol=2e-8 if col!='cx' else 2e-5)
            count+=len(rows)
    if count!=5200:raise ArithmeticError('Incomplete reference')
    if out:
        from large_tables9 import save
        out.parent.mkdir(exist_ok=True,parents=True)
        save(out,audit)
    prob=max(r['max_abs_per_occurrence'] for r in audit if r['field'] in ('address','joint'))
    print('Rational reference verified',count,'outcomes. Maximum probability difference',prob,flush=True)

def check_lists(run,root,groups,out):
    records=[]
    for group,d in groups:
        data=load_group(root,group,d)
        # First list, largest list and the list with the most spurious marks at the optimum.
        for i in sorted(set([0,int(np.argmax(data[:,0,0])),int(np.argmax(data[:,STATIC,0]))])):
            panel=data[i]
            n=int(panel[0,0])
            indices=[1,2,3,math.ceil(5*math.sqrt(d)),math.ceil(19*math.sqrt(d)),
                     math.ceil(20*math.sqrt(d)),math.ceil(21*math.sqrt(d)),math.ceil(22*math.sqrt(d))]
            for key in ('fixed21','adaptive2','hold7','hold2reset','adaptive4','jump2'):
                a=real_law(panel,key,indices)
                b=costs(run,data[i:i+1],key,indices,period=2*math.ceil(160*math.sqrt(d)),bits=46)
                w=int(panel[1,0])
                for name in FIELDS:
                    # The cumulative transform has an explicit positive high-order tail.
                    # Bound early-cost alias in natural units, check late budgets relatively.
                    limit=(2e-9 if name in ('reads','phases','checks') else
                           5e-4 if name=='cx' else 2e-12)
                    np.testing.assert_allclose(a[name]/w,b[name]/w,atol=limit,rtol=2e-10,
                                               err_msg=str((group,d,i,key,name)))
                np.testing.assert_allclose(a['mass'],w,rtol=5e-12)
                records.append(dict(group=group,d=d,index=i,n=n,policy=key,budgets=len(indices),
                     max_error_abs=max(np.max(abs(a[k]-b[k]))/w for k in ['address','joint']),
                     max_rel_cx=np.max(abs(a['cx'][3:]/b['cx'][3:]-1)),
                     max_rel_reads=np.max(abs(a['reads'][3:]/b['reads'][3:]-1))))
                print(group,d,i,n,key,records[-1]['max_error_abs'],flush=True)
    with out.open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    print('Verified',len(records),'list-policy checks',sum(r['budgets'] for r in records),'budgets.',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evidence',type=Path,default=Path('evidence'))
    p.add_argument('--inputs',type=Path,default=DEFAULT_ROOT/'inputs')
    p.add_argument('--out',type=Path,default=DEFAULT_ROOT/'report/time_audit.csv')
    p.add_argument('--library',type=Path)
    p.add_argument('--skip-four',action='store_true')
    p.add_argument('--examples',nargs='*',default=['r1hz:512','ampds52:1024','original:2048','original:4096'])
    args=p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        run=library(args.library or compile_law(Path(tmp)/'large_law.so'))
        if not args.skip_four:test_four(run,args.evidence,args.out.with_name('rational_audit.csv'))
        if args.examples:
            examples=[(group,int(d)) for group,d in [s.split(':') for s in args.examples]]
            args.out.parent.mkdir(exist_ok=True,parents=True)
            check_lists(run,args.inputs,examples,args.out)

if __name__=='__main__':main()
