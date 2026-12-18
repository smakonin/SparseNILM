"""Two-reading precision sweep against the original states and AMPds submeters."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from codec8 import BITS, CASES, PRECISIONS, candidates, save, stream
from experiment import read_case
from packed_cost import check,costs
from truth import decode,features,measures


def evaluate(case):
    model,pairs,reference,_ = read_case(case)
    order = {(x,y):j for j,(x,y,freq) in enumerate(pairs)}
    obs = stream(case)
    which = np.array([order[x,y] for x,y in zip(obs,obs[1:])])
    np.testing.assert_array_equal(np.bincount(which),[freq for x,y,freq in pairs])
    count = len(PRECISIONS)
    predictions = np.zeros((count+1,len(pairs)),np.int64)
    totals = defaultdict(lambda:np.zeros(count,np.int64))
    unsupported = singleton = scans = work = checked = 0
    examples = []
    stride = (1 << (BITS-np.array(PRECISIONS)))[:,None]
    for j,((x,y,freq),ref) in enumerate(zip(pairs,reference,strict=True)):
        a,b,dst,original = candidates(model,x,y)
        n = len(a)
        if not n:
            if ref['best'] or ref['k']:
                raise ArithmeticError('Reference support mismatch')
            unsupported += freq
            continue
        best = int(original.argmax())
        if (dst[best],original[best])!=(ref['k'],ref['best']):
            raise ArithmeticError('Original score or tie mismatch')
        predictions[-1,j] = dst[best]
        if n==1:
            predictions[:-1,j] = dst[0]
            singleton += freq
            continue
        scans += freq
        work += freq*n
        left = (a+stride//2)//stride
        right = (b+stride//2)//stride
        values = left+right
        win = values.argmin(axis=1)
        predictions[:-1,j] = dst[win]
        coarse = values.min(axis=1,keepdims=True)
        close = values<=coarse+1
        exact = values[-1]
        refined = np.where(close,exact,np.iinfo(np.int64).max).argmin(axis=1)
        if np.any(refined!=win[-1]) or not np.all(close[:,exact==exact.min()]):
            raise ArithmeticError('Refinement lost an optimum')
        band = values<=coarse+2
        recovered = np.where(band,original,-1.).argmax(axis=1)
        totals['float_refine_changes'] += freq*(dst[recovered]!=dst[best])
        totals['float_refine_words'] += freq*band.sum(axis=1)
        totals['float_ambiguous'] += freq*(band.sum(axis=1)>1)
        totals['float_rescore_words'] += freq*np.where(band.sum(axis=1)>1,band.sum(axis=1),0)
        totals['refined_words'] += freq*close.sum(axis=1)
        totals['rescore_words'] += freq*np.where(close.sum(axis=1)>1,close.sum(axis=1),0)
        totals['ambiguous'] += freq*(close.sum(axis=1)>1)
        totals['edge_changes'] += freq*(win!=win[-1])
        totals['lost_score'] += freq*(exact[win]>exact.min())
        totals['tied_min'] += freq*((values==coarse).sum(axis=1)>1)
        totals['float_score_loss'] += freq*(original[win]!=original[best])
        if dst[win[-1]]!=dst[best] or np.any(dst[win]!=dst[win[-1]]):
            if dst[best]!=dst[win[-1]]:
                top = win[-1]
                print(case,x,y,freq,'float and fixed leaders',best,top,
                      'float gap in ULPs',(original[best]-original[top])/np.spacing(original[best]),
                      'integer gap',exact[best]-exact[top],flush=True)
            f0 = ','.join(str(f) for f,k in zip(PRECISIONS,win,strict=True)
                          if dst[k]!=dst[win[-1]])
            examples.append(dict(case=case,x=x,y=y,frequency=freq,supported=n,
                                 float_id=dst[best],reference_id=dst[win[-1]],
                                 float_gap_ulps=(original[best]-original[win[-1]])/np.spacing(original[best]),
                                 reference_gap=exact[best]-exact[win[-1]],changed_precisions=f0))
        read,phase,width = costs(left,right)
        totals['read_cx'] += freq*read
        totals['first_cx'] += freq*phase
        totals['peak_qubits'] = np.maximum(totals['peak_qubits'],width)
        totals['summed_qubits'] += freq*width
        # Deterministic spot check spanning the stream, before reading any metrics.
        if j in (0,len(pairs)//2,len(pairs)-1):
            for k in (0,4,8,12,16,count-1):
                check(left[k],right[k],PRECISIONS[k],expected=(read[k],phase[k],width[k]))
                checked += 1
    raw,truth,hidden = features(case)
    expanded = predictions[:,which]
    base = decode(expanded[-2],model.radices)
    summary,appliances = [],[]
    for k,f in enumerate((*PRECISIONS,'float')):
        ids = expanded[k]
        for result in measures(raw,truth,hidden,ids,base):
            if result['load']=='all':
                pooled = result
            appliances.append(dict(case=case,f=f,**result))
        extra = {key:(v[k] if f!='float' else '') for key,v in totals.items()}
        summary.append(dict(case=case,f=f,pairs=len(which),unsupported=unsupported,
                            singletons=singleton,searchable=scans,live_words=work,
                            joint_changes=int((ids!=expanded[-2]).sum()),
                            vs_float=int((ids!=expanded[-1]).sum()),**extra,**pooled))
    print(case,checked,'gate checks',unsupported,'unsupported',flush=True)
    return summary,appliances,examples,dict(case=case,checked=checked)


def main(folder,jobs):
    folder.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(evaluate,sorted(CASES)))
    groups = list(zip(*results))
    for name,rows in zip(('pairs','appliances','differences'),groups[:3],strict=True):
        save(folder/(name+'.csv'),[r for block in rows for r in block])
    save(folder/'spot_checks.csv',list(groups[-1]))


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('output'))
    ap.add_argument('--jobs',type=int,default=1)
    args = ap.parse_args()
    main(args.out,args.jobs)
