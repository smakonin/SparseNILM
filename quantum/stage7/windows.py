"""One maximum-fan-in interior reduction per supported AMPds window."""
import argparse
from pathlib import Path

import numpy as np

from layouts import LAYOUTS, make_layout, problem, save
from streams import CASES,stream
from trellis import Decoder
from run import phase_stats,verify_score
from gates import execute
from verify import operands


def peak(w):
    """First layer and destination win a fan-in tie."""
    best = 0
    prefix = w.initial
    for step,s in enumerate(w.layers[:-1],1):
        j = int(s.count.argmax())
        n = int(s.count[j])
        if n>best:
            sl = slice(s.first[j],s.first[j]+n)
            selected = step,j,prefix[s.src[sl]],s.b[sl]
            best = n
        prefix = np.minimum.reduceat(prefix[s.src]+s.b,s.first)
    return selected


def measure(case):
    d = Decoder(case)
    obs = stream(case)
    for i in np.linspace(0,len(obs)-8,33,dtype=int):
        w = d.build(obs[i:i+8])
        if w is None:
            continue
        step,dest,a,b = peak(w)
        p = problem(a,b)
        for name in LAYOUTS:
            make = make_layout(name)
            operands(p,verify_score(p,make)[0])
            c = make(p,0)
            np.testing.assert_array_equal(execute(c),p.better_mask(0))
            s = phase_stats(c)
            yield dict(case=case,start=int(i),step=step,destination_index=dest,
                       n=len(a),layout=name,qubits=c.n,read_cx=s['rom_cx_equivalent'],
                       first_phase_cx=s['cx_equivalent'],depth=s['depth'])


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('output'))
    out = ap.parse_args().out
    out.mkdir(parents=True,exist_ok=True)
    all_rows = []
    for case in sorted(CASES):
        all_rows.extend(measure(case))
    save(out/'windows.csv',all_rows)
