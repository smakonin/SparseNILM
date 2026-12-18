"""Optional small phase-plus-diffusion checks in Qiskit Aer."""
import argparse
import json
from pathlib import Path

import numpy as np

from layouts import make_layout,problem
from factors import path
from aer_check import check_problem,qiskit,qiskit_aer


def cases():
    # One padded address, repeated scores and both operand polarities.
    a = np.array([14,2,1,3,0,6,5],np.int64)
    b = np.array([2,4,7,3,9,0,2],np.int64)
    for name in ('tree','row','bank2','bank4'):
        yield name,a,b,6
    for name in ('structured','partials'):
        for mixed in (False,True):
            record = path(8,mixed)[0][3]
            a,b = record[2:4]
            yield name,a,b,int((a+b).argmax())


def main(folder):
    folder.mkdir(parents=True,exist_ok=True)
    rows = []
    for k,(name,a,b,old) in enumerate(cases()):
        p = problem(a,b)
        label = f'check_{k}_{name}'
        result = check_problem(p,old,make_layout(name),label,0,0,folder)
        result.update(layout=name,prefix=a.tolist(),link=b.tolist())
        rows.append(result)
        print(label,result['marked'],result['max_probability_error'],flush=True)
    (folder/'aer.json').write_text(json.dumps(dict(qiskit=qiskit.__version__,
                  aer=qiskit_aer.__version__,cases=rows),indent=2)+'\n')


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('output'))
    main(ap.parse_args().out)
