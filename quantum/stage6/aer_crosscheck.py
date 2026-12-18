"""Independent Aer checks for two filtered synthetic comparisons."""
import argparse
import json
from pathlib import Path

from cost import row
from trellis import compiler, problem, reduce_ids, subset
from aer_check import check_problem, qiskit, qiskit_aer


def run(folder):
    checks = []
    for n in (365,512):
        p = problem(*row(n))
        ids = reduce_ids(p,'frontier')
        reduced = subset(p,ids)
        result = check_problem(reduced,0,compiler('packed'),f'balanced_{n}',0,0,folder,
                               '_filtered')
        result.update(n=n,original=ids.tolist())
        checks.append(result)
        print(n,result['marked'],result['max_probability_error'],flush=True)
    (folder/'aer.json').write_text(json.dumps(dict(qiskit=qiskit.__version__,
                        aer=qiskit_aer.__version__,cases=checks),indent=2)+'\n')


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('output'))
    args = ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    run(args.out)
