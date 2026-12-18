"""Count and check gate lists for both encodings on fixed real inputs."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from encoding import CASES, Spec, load, prepare
from gates import compile_oracle, execute
from run import phase_stats, verify_score


def measure(args):
    case, x, y = args
    m, n = load(case)
    rows = []
    for spec in (Spec(), Spec('product',32,0)):
        p = prepare(m,n,x,y,spec)
        clean, words, valid = verify_score(p)
        old = int(np.flatnonzero(valid)[0]) if valid.any() else 0
        phase = compile_oracle(p,old)
        mask = execute(phase)
        np.testing.assert_array_equal(mask, p.better_mask(old))
        unprep = phase.sections['uncompute']
        row = dict(case=case,previous=x,current=y,encoding=spec.name,edges=len(p.source),
                   sources=len(p.left)-1,positive=int(valid.sum()),addresses=p.size,
                   threshold_address=old,marked=int(mask.sum()),index_qubits=p.addr_bits,
                   score_bits=p.score_bits,score_qubits=clean.n,
                   score_cx_equivalent=clean.stats()['cx_equivalent'], **phase_stats(phase))
        assert unprep*2 + phase.sections['compare_or_copy'] == len(phase.ops)
        row.update(**phase.sections)
        rows.append(row)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('resources.csv'))
    parser.add_argument('--jobs', type=int, default=1)
    args=parser.parse_args()
    jobs = [(case,58,60) for case in CASES] + [('paper_15',133,147),('paper_19',607,607),
                                              ('week_19',519,152),('week_02',530,574)]
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = [r for block in pool.map(measure,jobs) for r in block]
    with args.out.open('w', newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print('Verified score and phase for',len(rows),'circuits of each type and',
          sum(r['addresses'] for r in rows),'addresses per type')
