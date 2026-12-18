"""Cross-check small Stage 4 circuits with one ideal Grover step in Qiskit Aer."""
import argparse
import json
from pathlib import Path

from access import compiler, load, prepare, reduce_ids, subset
from aer_check import check_problem, qiskit, qiskit_aer


def run(out):
    cases = []
    for case, x, y, old, method in [
        ('week_02', 530, 574, 3, 'unary'),
        ('week_02', 530, 574, 3, 'packed'),
        ('week_02', 530, 574, 3, 'block4'),
        ('week_19', 58, 60, 0, 'frontier'),
    ]:
        m,n = load(case)
        base = prepare(m, n, x, y)
        p = subset(base, reduce_ids(base, method))
        row = check_problem(p, old, compiler(method), case, x, y, out, '_'+method)
        row['method'] = method
        print(method, row['max_probability_error'], flush=True)
        cases.append(row)
    result = dict(qiskit=qiskit.__version__, aer=qiskit_aer.__version__, cases=cases)
    (out/'aer.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=Path('output'))
    folder = ap.parse_args().out
    folder.mkdir(parents=True, exist_ok=True)
    run(folder)
