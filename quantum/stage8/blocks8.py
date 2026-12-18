"""All complete stride-seven windows. Report every supported path and its loads."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from codec8 import BITS, CASES, PRECISIONS, Decoder, save, stream
from paths8 import walk
from trellis import exact
from truth import decode, features, measures


def evaluate(case):
    obs = stream(case)
    d = Decoder(case)
    raw,truth,hidden = features(case)
    levels = (*PRECISIONS,'float')
    results = {f:Counter() for f in levels}
    data = {f:[] for f in levels}
    selected = []
    starts = range(0,len(obs)-7,7)
    checked = 0
    for i in starts:
        w = d.build(obs[i:i+8])
        if w is None:
            continue
        checked += 1
        base = exact(w)[0]
        floating = exact(w,True)[0]
        selected.extend(range(i,i+7))
        for f in levels:
            if f=='float':
                path = floating
            elif f==BITS:
                path = base
            else:
                path = walk(w,f,0)[0]
            data[f].extend(w.states(d.model,path)[1:])
            results[f]['path'] += int(path!=base)
            results[f]['endpoint'] += int(path[-1]!=base[-1])
            results[f]['vs_float'] += int(path!=floating)
    baseline = decode(data[BITS],raw['Km'])
    summary,loads = [],[]
    for f in levels:
        c = results[f]
        ids = data[f]
        summary.append(dict(case=case,f=f,windows=len(starts),supported=checked,
                            unsupported=len(starts)-checked,tail=(len(obs)-1)%7,
                            path_changes=c['path'],endpoint_changes=c['endpoint'],
                            vs_float_paths=c['vs_float'],scored=len(ids),
                            joint_changes=int(np.count_nonzero(np.array(ids)!=data[BITS]))))
        for r in measures(raw,truth[selected],hidden[selected],ids,baseline):
            loads.append(dict(case=case,f=f,**r))
    print(case,checked,'supported of',len(starts),flush=True)
    return summary,loads


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('output'))
    ap.add_argument('--jobs',type=int,default=1)
    args = ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        groups = list(pool.map(evaluate,sorted(CASES)))
    save(args.out/'blocks.csv',[r for rows,_ in groups for r in rows])
    save(args.out/'block_accuracy.csv',[r for _,rows in groups for r in rows])
