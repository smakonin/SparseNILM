"""Expected change in current estimates at a shorter search budget.

For a fixed list, replace the terminal wrong-state indicator by (i) a
signed change in the sum of absolute errors against measured current and
(ii) the absolute distance to the predictions of the integer scan. This
replacement is only for offline evaluation. The search cannot see either
the optimum or the submeter data. All currents in the panels are in dA.
"""
import argparse
from collections import Counter,defaultdict
import csv
from fractions import Fraction
import gzip
from pathlib import Path
import tempfile
import math
import numpy as np

from forward9 import SparseModel,read_model,decode,rows_for,digest
from large_inputs9 import encode_batch
from large_law9 import costs,compile_law,library
from oracle9 import compress
from query_target9 import HOMES,eligible,size,budget,write_rows,totals,histogram


def records(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))


def currents(raw,ids):
    states=decode(ids,raw['Km'])
    return np.column_stack([np.take(peaks,indices) for peaks,indices in
                            zip(raw['bin_peaks'],states.T,strict=True)]).astype(np.int64)


def panel_metrics(folder,item,bounds,parts):
    test=folder/('test'+item['block']+'.npy')
    path=folder/item['file']
    if (digest(gzip.decompress(path.read_bytes()))!=item['model_sha256'] or
            digest(test.read_bytes())!=item['test_sha256']):
        raise ValueError('Input digest mismatch')
    model=SparseModel(path)
    raw=read_model(path)
    data=np.load(test,allow_pickle=False)
    truth=np.asarray(data[1:,1:1+int(item['loads'])],dtype=np.int64)
    pair=defaultdict(list)
    for t,(x,y) in enumerate(zip(data[:-1,0],data[1:,0])):pair[int(x),int(y)].append(t)
    reference=np.zeros(len(truth),np.int64)
    for (x,y),at in pair.items():
        r=rows_for(model,x,y)
        if r is None:continue
        a,b,dest=compress(r[0],21),compress(r[1],21),r[2]
        n=len(a)
        i=int(np.argmin(a+b))
        reference[at]=dest[i]
        chosen=tuple(key for key,f2 in bounds.items() if eligible(n,f2))
        if not chosen:continue
        # The address order is the original sparse order, including ties.
        unique,index=np.unique(dest,return_inverse=True)
        levels=currents(raw,unique)
        base=levels[index[i]]
        distance=(np.abs(levels-base).sum(axis=1)*len(at))[index]
        absolute=np.zeros(len(unique),np.int64)
        for value in truth[at]:
            absolute+=np.abs(levels-value).sum(axis=1)
        delta=absolute[index]-absolute[index[i]]
        if (np.any(np.abs(delta)>distance) or np.any(distance>=2**31)
                or delta[i] or distance[i]):
            raise ArithmeticError('Invalid current difference')
        order=np.argsort(a+b,kind='stable')
        # Sum over the real occurrences now, giving a panel weight of one.
        scores=np.stack((delta,distance))[:,np.r_[order,0]].astype(np.int32)
        parts[size(n),chosen].append((a,b,dest,len(at),scores))
    error=int(np.abs(truth-currents(raw,reference)).sum())
    return dict(block=item['block'],loads=item['loads'],decisions=len(truth),
                predictions=int(truth.size),actual_dA=int(truth.sum()),absolute_error_dA=error)


def evaluate(evidence,group,run,jobs,mult,bits):
    folder=evidence/'households'/group
    parts=defaultdict(list)
    bounds={'common_10.5':Fraction(441,4)}
    if group=='r1hz':bounds['rounded_11.75']=Fraction(2209,16)
    originals=records(folder/'forward_loads.csv')
    values=[]
    for row in records(folder/'forward_manifest.csv'):
        if row['loads']=='19':continue
        v=panel_metrics(folder,row,bounds,parts)
        recorded=[r for r in originals if r['block']==v['block'] and r['loads']==v['loads']
                  and r['policy']=='fixed21' and r['load']=='all']
        if len(recorded)!=2 or not all(int(r[k])==v[k] for r in recorded for k in
            ('predictions','actual_dA','absolute_error_dA')):
            raise ArithmeticError('Current predictions differ from the integer reference')
        values.append(v)
    print(group,len(values),'models independently checked',flush=True)
    target={k:sum(v[k] for v in values) for k in
            ['decisions','predictions','actual_dA','absolute_error_dA']}
    acc=1-target['absolute_error_dA']/(2*target['actual_dA'])
    h=histogram(evidence,group)
    work=defaultdict(float)
    count=Counter()
    lists=Counter()
    for (d,chosen),rows in sorted(parts.items()):
        panels=[]
        for start in range(0,len(rows),64):
            panels.append(encode_batch([(a,b,dest,freq) for a,b,dest,freq,_ in rows[start:start+64]],d))
        data=np.concatenate(panels)
        del panels
        for key in chosen:
            count[key]+=int(data[:,1,0].sum())
            lists[key]+=len(rows)
        b=sorted({budget(d,bounds[k]) for k in chosen}|{budget(d,441)})
        # Change only the output weight. Every transition and phase cost
        # is identical for the two calculations and the indicators.
        data[:,1,0]=1
        for j,metric in enumerate(['delta','distance']):
            for i,(a,_,_,_,scores) in enumerate(rows):
                data[i,3,:len(a)+1]=scores[j]
            v=costs(run,data,'adaptive2',b,period=2*math.ceil(mult*math.sqrt(d)/2),bits=bits,jobs=jobs)
            for key in chosen:
                work[key,metric]+=float(v['joint'][b.index(budget(d,bounds[key]))])
                work[key,metric+'21']+=float(v['joint'][b.index(budget(d,441))])
        print(group,d,len(rows),'lists',flush=True)
        del data
    results=[]
    for key,f2 in bounds.items():
        scan,direct,charged,calls,saved=totals(h,f2)
        if calls!=count[key]:raise ArithmeticError('Wrong number of occurrences')
        for suffix,factor in [('',math.sqrt(f2)),('21',21.)]:
            delta=work[key,'delta'+suffix]
            dist=work[key,'distance'+suffix]
            if not (0<=abs(delta)<=dist):raise ArithmeticError('Impossible error')
            result=dict(group=group,selected_at=key,factor=factor,lists=lists[key],calls=calls,
                  **target,integer_accuracy_pct=100*acc,expected_delta_absolute_error_dA=delta,
                  expected_distance_dA=dist,
                  distance_mae_A=dist/(10*target['predictions']),
                  expected_accuracy_pct=100*acc-50*delta/target['actual_dA'],
                  delta_accuracy_pp=-50*delta/target['actual_dA'],
                  absolute_bound_pp=50*dist/target['actual_dA'])
            print(group,key,factor,'accuracy change in percentage points',result['delta_accuracy_pp'],
                  'absolute contribution bound',result['absolute_bound_pp'],flush=True)
            results.append(result)
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evidence',type=Path,default=Path('evidence'))
    p.add_argument('--out',type=Path,default=Path('output/query_target'))
    p.add_argument('--library',type=Path)
    p.add_argument('--period-mult',type=int,default=128)
    p.add_argument('--bits',type=int,default=44)
    p.add_argument('--jobs',type=int,default=4)
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        run=library(args.library or compile_law(Path(tmp)/'large_law.so'))
        results=[]
        for g in HOMES:
            results.extend(evaluate(args.evidence,g,run,args.jobs,args.period_mult,args.bits))
            write_rows(args.out/'current.csv',results)
