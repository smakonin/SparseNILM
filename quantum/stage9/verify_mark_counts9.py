"""Check all marked counts in the large-list panels by grouping complete scores.

For each score bucket h=floor((a+b)/u), the separately truncated
sum is either h or h-1. A candidate from the next bucket is marked
only if its discarded remainders produce a carry. No sort of coarse
keys, batched offsets or search for a threshold enters this check.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json
import math

import numpy as np
from large_inputs9 import COHORTS, WIDTHS, STATIC, streams, load_group
from large_law9 import DEFAULT_ROOT
from large_tables9 import save


def by_carry(a,b,u):
    """Return counts in ascending full-key order, with the incumbent excluded."""
    bucket=(a+b)//u
    if np.any(np.diff(bucket)<0):raise ValueError('Supply the complete key order')
    start=np.r_[0,1+np.flatnonzero(np.diff(bucket))]
    end=np.r_[start[1:],len(a)]
    emits=np.add.reduceat((a%u+b%u)>=u,start,dtype=np.int64)
    incoming=np.zeros_like(emits)
    incoming[:-1]=emits[1:]*(np.diff(bucket[start])==1)
    return np.repeat(end-1+incoming,end-start)


def verify(group,evidence,root):
    panels={int(d):load_group(root,group,int(d)) for d in
            json.loads((root/(group+'.json')).read_text())}
    per=defaultdict(Counter)
    indices=Counter()
    for name,model,pairs,extract in streams(evidence,group):
        for x,y,freq in pairs:
            rows=extract(model,x,y)
            if rows is None:continue
            n=len(rows[0])
            if n<2:continue
            d=1<<(n-1).bit_length()
            if n<=math.isqrt(400*d-1)+2:continue
            rec=panels[d][indices[d]]
            indices[d]+=1
            a,b=((np.asarray(x,dtype=np.int64)+4)//8 for x in rows[:2])
            rank=np.arange(n)
            order=np.lexsort((rank,a+b))
            a,b=a[order],b[order]
            dest=np.asarray(rows[2])[order]
            addr0=int(np.flatnonzero(order==0)[0])
            if (n,freq,addr0)!=tuple(rec[:3,0]):raise ArithmeticError('Order or frequency differs')
            if not np.array_equal(dest!=dest[0],rec[3,:n]) or rec[3,n]!=int(dest[addr0]!=dest[0]):
                raise ArithmeticError('Terminal state indicator')
            last=None
            for j,f in enumerate(WIDTHS):
                counts=rank if f==21 else by_carry(a,b,2**(21-f))
                plane=STATIC+2*j
                if not np.array_equal(counts,rec[plane,:n]):
                    raise ArithmeticError((group,name,d,n,f,'Mark count'))
                if n<d and rec[plane,n]!=n:raise ArithmeticError('Padding count')
                if np.any(counts<rank) or (last is not None and np.any(last<counts)):
                    raise ArithmeticError('Improvement or nesting')
                last=counts
                per[d,f].update(lists=1,calls=int(freq),live_ranks=n,padding=int(n<d),
                                marks=int(counts.sum()),false_marks=int((counts-rank).sum()))
    if sum(indices.values())!=COHORTS[group][0] or any(indices[d]!=len(p) for d,p in panels.items()):
        raise ArithmeticError('Some lists were not checked')
    records=[dict(group=group,d=d,width=f,**row) for (d,f),row in sorted(per.items())]
    print(group,sum(indices.values()),'lists',sum(r['live_ranks'] for r in records),'rank and width checks',flush=True)
    return records


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,default=DEFAULT_ROOT/'inputs')
    p.add_argument('--evidence',type=Path,default=Path('evidence'))
    p.add_argument('--out',type=Path,default=DEFAULT_ROOT/'report/mark_counts.csv')
    p.add_argument('--groups',nargs='+',default=list(COHORTS),choices=COHORTS)
    args=p.parse_args()
    rows=[r for g in args.groups for r in verify(g,args.evidence,args.inputs)]
    args.out.parent.mkdir(exist_ok=True,parents=True)
    save(args.out,rows)
