"""Propagate compressed costs and compare all selected paths with Stage 7."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

from codec8 import BITS, CASES, PRECISIONS, Decoder, compress, save, stream
from trellis import exact, trace, winners
from packed_cost import check
from truth import decode, features, measures


def walk(w,f,target):
    prev = compress(w.initial,f)
    parents = []
    for step,layer in enumerate(w.layers):
        a = prev[layer.src]
        b = compress(layer.b,f)
        if step==target:
            j = int(layer.count.argmax())
            sl = slice(layer.first[j],layer.first[j]+layer.count[j])
            operands = a[sl],b[sl]
        costs = a+b
        win = winners(costs,layer)
        parents.append(layer.src[win])
        prev = costs[win]
    last = int(prev.argmin())
    return trace(w,parents,last),parents,operands


def evaluate(case):
    d = Decoder(case)
    obs = stream(case)
    raw,truth,hidden = features(case)
    selected = []
    predictions = {f:[] for f in PRECISIONS}
    rows = []
    for start in np.linspace(0,len(obs)-8,33,dtype=int):
        w = d.build(obs[start:start+8])
        if w is None:
            raise ArithmeticError('Window support changed')
        step = int(np.argmax([s.count.max() for s in w.layers[:-1]]))
        base,parents,_ = walk(w,BITS,step)
        if base!=exact(w)[0]:
            raise ArithmeticError('Stage 5 path changed')
        selected.extend(range(start,start+7))
        for f in PRECISIONS:
            choices,back,(a,b) = walk(w,f,step)
            predictions[f].extend(w.states(d.model,choices)[1:])
            changed = sum(int((x!=y).sum()) for x,y in
                          zip(back[:-1],parents[:-1],strict=True))
            row = dict(case=case,start=start,f=f,n=len(a),step=step+1,
                       destination_index=int(w.layers[step].count.argmax()),
                       interior=sum(len(p) for p in parents[:-1]),
                       interior_changes=changed,path_change=int(choices!=base),
                       endpoint_change=int(choices[-1]!=base[-1]),
                       changed_positions=int(np.count_nonzero(np.array(choices)!=base)))
            for layout in ('packed','row'):
                read,phase,width = check(a,b,f,layout)
                row.update({layout+'_read':read,layout+'_phase':phase,layout+'_qubits':width})
            rows.append(row)
    base = decode(predictions[BITS],raw['Km'])
    accuracy = [dict(case=case,f=f,**result) for f,ids in predictions.items()
                for result in measures(raw,truth[selected],hidden[selected],ids,base)]
    print(case,'checked',len(rows),'paths',flush=True)
    return rows,accuracy


def main(folder,jobs):
    folder.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        groups = list(pool.map(evaluate,sorted(CASES)))
    save(folder/'paths.csv',[r for rows,_ in groups for r in rows])
    save(folder/'path_accuracy.csv',[r for _,rows in groups for r in rows])


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('output'))
    ap.add_argument('--jobs',type=int,default=1)
    args = ap.parse_args()
    main(args.out,args.jobs)
