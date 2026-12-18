"""Check large-list costs and marks by constructing the actual reversible circuits.

For the same lists as verify_large9, use the best, middle and worst live
incumbents, and a padding incumbent when available. Exercise every bit
width used in the thirteen methods. No QPU, account or Qiskit is required.
"""
import argparse
from collections import defaultdict
import math
from pathlib import Path

import numpy as np

from large_inputs9 import WIDTHS,STATIC,load_group,streams
from large_law9 import DEFAULT_ROOT
from large_tables9 import save
from oracle9 import validate,compress,ladder_cx


def wanted(root,group,d):
    data=load_group(root,group,d)
    return {i:data[i] for i in {0,int(np.argmax(data[:,0,0])),int(np.argmax(data[:,STATIC,0]))}}


def audit(evidence,root,group,sizes):
    checks={d:wanted(root,group,d) for d in sizes}
    counts=defaultdict(int)
    for model_name,model,pairs,extract in streams(evidence,group):
        for x,y,num in pairs:
            row=extract(model,x,y)
            if row is None:continue
            n=len(row[0])
            if n<2:continue
            d=1<<(n-1).bit_length()
            if d not in checks or n<=math.ceil(20*math.sqrt(d))+1:continue
            idx=counts[d]
            counts[d]+=1
            if idx not in checks[d]:continue
            item=checks[d].pop(idx)
            a,b=(np.asarray(compress(w,21)) for w in row[:2])
            order=sorted(range(n),key=lambda i:(int(a[i])+int(b[i]),i))
            if (n,num,order.index(0))!=tuple(item[:3,0]):
                raise ArithmeticError('Selected list identity')
            dst=np.asarray(row[2])
            np.testing.assert_array_equal(dst[order]!=dst[order[0]],item[3,:n])
            if int(dst[0]!=dst[order[0]])!=item[3,n]:
                raise ArithmeticError('Fallback destination')
            for r in [0,n//2,n-1]+([n] if n<d else []):
                old=order[r] if r<n else n
                for j,f in enumerate(WIDTHS):
                    mask,stats,_=validate(a,b,21,f,old)
                    plane=STATIC+2*j
                    total=int(mask.sum())
                    cost=stats['cx_equivalent']+ladder_cx(d.bit_length()-1)
                    if total!=item[plane,r] or cost!=item[plane+1,r]:
                        raise ArithmeticError((group,d,idx,n,r,f,total,cost))
                    if not all(mask[i] for i in order[:r]) or any(mask[n:]) or mask[old]:
                        raise ArithmeticError('Improver, padding or incumbent mask')
                    yield dict(group=group,model=model_name,d=d,index=idx,n=n,rank=r,
                               width=f,marks=total,cx=cost,addresses=len(mask))
            print(group,d,idx,n,'all widths and incumbents passed',flush=True)
            if not any(checks.values()):return
    if any(checks.values()):raise ArithmeticError('Missing circuit example')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,default=DEFAULT_ROOT/'inputs')
    p.add_argument('--evidence',type=Path,default=Path('evidence'))
    p.add_argument('--out',type=Path,default=DEFAULT_ROOT/'report/circuits.csv')
    args=p.parse_args()
    rows=[]
    for group,sizes in [('r1hz',[512]),('ampds52',[1024]),('original',[2048,4096])]:
        rows.extend(audit(args.evidence,args.inputs,group,sizes))
    args.out.parent.mkdir(exist_ok=True,parents=True)
    save(args.out,rows)
    print(len(rows),'circuits,',sum(r['addresses'] for r in rows),'basis states.')
