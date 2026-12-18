"""Independent address-level audit of the four-candidate cost and error curves.

Compute expected outcomes backwards by remaining budget. Use Boolean masks and
actual Grover amplitudes, without grouping by mark counts, computing ranks or
using the integer path weights in matched4.py. One pass checks every list.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from matched4 import POLICIES,MAX_FACTOR,materialize
from oracle9 import predicate


def audit_one(inputs,prices,levels,response,max_budget):
    n=len(inputs)
    width=len(levels)
    # The state is the original address, precision and choice of one or two powers.
    a,b,dst,freq=(np.stack([r[j] for r in inputs]) for j in range(4))
    score=a+b
    optimum=np.argmin(score,axis=1)
    target=dst[np.arange(n),optimum]
    addr=np.arange(4)
    improve=((score[:,None,:]<score[:,:,None]) |
             ((score[:,None,:]==score[:,:,None]) & (addr[None,:]<addr[:,None])))
    # Direct costs for different addresses, with the original address as the index.
    unit_cost=np.stack([prices[f] for f in levels],axis=1)
    ordering=np.argsort(score,axis=1,kind='stable')
    undo=np.argsort(ordering,axis=1)
    unit_cost=np.take_along_axis(unit_cost,undo[:,None,:],axis=2)
    masks=np.array([[[predicate(x,y,21,f,i) for i in range(4)] for f in levels]
                    for x,y,_,_ in inputs])
    if (improve[:,None,:,:] & ~masks).any():
        raise ArithmeticError('Lost improvement')
    # U|s> has signed entries +/- 1/2. Apply inversion about the mean once.
    signed=np.where(masks,-.5,.5)
    probabilities=(np.full_like(signed,.25),(2*signed.mean(axis=3,keepdims=True)-signed)**2)
    loss=masks & ~improve[:,None,:,:]
    move=[]
    for prob in probabilities:
        upgrade=(prob*loss).sum(axis=3) if response!='hold' else np.zeros_like(unit_cost)
        win=prob*improve[:,None,:,:]
        stay=1-win.sum(axis=3)-upgrade
        read=1-np.diagonal(prob,axis1=2,axis2=3)
        move.append((win,upgrade,stay,read))
    # An unaffordable draw terminates with the current address, at no extra cost.
    stop=np.zeros((n,width,4,5))
    stop[...,0]=(addr!=optimum[:,None])[:,None,:]
    stop[...,1]=(dst!=target[:,None])[:,None,:]
    prev=[(stop,stop)]
    for t in range(max_budget):
        if t==0:
            reset=grown=stop
        else:
            draws=[]
            for k,(win,advance,stay,read) in enumerate(move):
                if k+1>t:
                    draws.append(stop)
                    continue
                yes,no=prev[-1-k]
                v=np.matmul(win,yes)+stay[...,None]*no
                if response=='raise':
                    v[:,:-1]+=advance[:,:-1,...,None]*yes[:,1:]
                elif response=='reset':
                    v+=advance[...,None]*yes
                v[...,2]+=k*unit_cost
                v[...,3]+=k
                v[...,4]+=read
                draws.append(v)
            reset=draws[0]
            grown=(reset+draws[1])/2
            prev=[prev[-1],(reset,grown)]
        expected=reset[:,0].mean(axis=1)
        expected[:,-1]+=1
        yield freq @ expected


def verify(folder):
    with (folder/'matched4_curve.csv').open(newline='') as h:
        curves=list(csv.DictReader(h))
    index={(row['policy'],int(row['budget'])):row for row in curves}
    if len(index)!=len(curves) or len(index)!=len(POLICIES)*MAX_FACTOR:
        raise ArithmeticError('Incomplete comparison')
    inputs,prices=materialize()
    outcomes={}
    for name,(levels,response) in POLICIES.items():
        for b,values in enumerate(audit_one(inputs,prices,levels,response,2*MAX_FACTOR),1):
            outcomes[name,b]=values
            if b%2:
                continue
            ref=index[name,b]
            expect=[float(ref[c]) for c in ('address','joint','cx','phases','reads')]
            np.testing.assert_allclose(values,expect,atol=0,rtol=3e-12,err_msg=f'{name} B={b}')
    print('Verified',len(index),'budget and policy combinations including all five outcomes.')
    limits=outcomes['fixed21',40][:2]
    with (folder/'matched4.csv').open(newline='') as h:
        best={r['policy']:r for r in csv.DictReader(h)}
    for name in POLICIES:
        passed=[b for b in range(2,2*MAX_FACTOR+1,2) if (outcomes[name,b][:2]<=limits).all()]
        if int(best[name]['budget'])!=min(passed):
            raise ArithmeticError(('Selected budget',name))
    # Sensitivity to allowing odd budgets too, keeping one budget across all lists.
    for step in (2,1):
        matches=[]
        for name in POLICIES:
            b=next(k for k in range(step,2*MAX_FACTOR+1,step)
                   if (outcomes[name,k][:2]<=limits).all())
            matches.append((outcomes[name,b][2],name,b))
        print('Budget step',step,'lowest costs',[(p,b,float(cx)) for cx,p,b in sorted(matches)[:3]])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('output'))
    verify(parser.parse_args().out)
