"""Aer check of full compressed phase and diffusion on small original pairs."""
import argparse
import json
from pathlib import Path
from codec8 import candidates, compress, encoded, make_layout
from encoding import load
from aer_check import check_problem, qiskit, qiskit_aer


def validate(folder):
    folder.mkdir(parents=True,exist_ok=True)
    rows = []
    for case in ('paper_02','week_02'):
        model,_ = load(case)
        a,b,_,_ = candidates(model,58,60)
        for f in (8,12,21,24):
            p = encoded(compress(a,f),compress(b,f),f)
            # Address one gives a nontrivial test on the nine-entry paper case.
            old = 1 if case=='paper_02' else 0
            result = check_problem(p,old,make_layout('packed'),case,58,60,folder)
            rows.append(result)
            print(case,f,result['marked'],result['max_probability_error'],flush=True)
    (folder/'aer.json').write_text(json.dumps(dict(qiskit=qiskit.__version__,
        aer=qiskit_aer.__version__,cases=rows),indent=2)+'\n')


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('output'))
    validate(ap.parse_args().out)
