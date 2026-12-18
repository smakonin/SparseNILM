"""Full forced searches with stage-7 metering and actual phase signs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from codec8 import CASES, candidates, compress, encoded, make_layout, save
from benchmark import run_search,trajectory,TRIALS
from packed_cost import check,costs
from encoding import load
from replay_frontier import phase_costs
from run import export,verify_score

LEVELS = (4,8,12,18,21,24)


def measure(task):
    case,x,y,out,qasm = task
    model,_ = load(case)
    a,b,dst,v = candidates(model,x,y)
    results = []
    for f in LEVELS:
        left,right = compress(a,f),compress(b,f)
        p = encoded(left,right,f)
        make = make_layout('packed')
        expected = [z[0] for z in costs(left[None,:],right[None,:])]
        read,first,width = check(left,right,f,expected=expected)
        n = len(a)
        base,prices = phase_costs(p)
        if read!=base or prices[0]!=first:
            raise ArithmeticError('Gate estimate disagrees with meter')
        run = run_search(p,n,prices,TRIALS)
        sample = trajectory(p,n,make,prices)
        if qasm and case=='paper_02' and f in (8,12,21,24):
            stem = f'{case}_{x}_{y}_f{f}'
            export(verify_score(p,make)[0],out/(stem+'_score'))
            export(make(p,0),out/(stem+'_phase_0'))
            (out/(stem+'_inputs.json')).write_text(json.dumps(dict(
                prefix=left.tolist(),link=right.tolist(),destination=dst.tolist(),
                fractional_bits=f,incumbent=0),indent=2)+'\n')
        win = int((left+right).argmin())
        results.append(dict(case=case,x=x,y=y,f=f,n=n,qubits=width,read_cx=read,
                            first_cx=first,addr=win,destination=dst[win],
                            floating=dst[v.argmax()],fixed=dst[(a+b).argmin()],
                            sample_miss=int(sample['sample_winner']!=win),**sample,**run))
    print(case,x,y,len(a),'supported candidates',flush=True)
    return results


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('output'))
    ap.add_argument('--jobs',type=int,default=1)
    ap.add_argument('--qasm',action='store_true')
    args = ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    cases = [(case,58,60) for case in sorted(CASES)]
    cases += [('paper_15',133,147),('paper_19',138,138)]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(measure,[(*key,args.out,args.qasm) for key in cases]))
    save(args.out/'searches.csv',[r for rows in results for r in rows])
