"""Independent small-circuit checks for two 19-load windows. No device calls."""
import argparse
import json
from pathlib import Path

from streams import stream
from trellis import Decoder, compiler, exact, final_candidates, problem
from aer_check import check_problem, qiskit, qiskit_aer


def run(out):
    case = 'week_19'
    d = Decoder(case)
    data = stream(case)
    results = []
    for length in (8,32):
        w = d.build(data[:length])
        prefix = exact(w)[2]
        ids = final_candidates(w,prefix)
        last = w.layers[-1]
        p = problem(prefix[last.src[ids]], last.b[ids])
        # Illustrate one improving address in the four-state case.
        old = 3 if length == 8 else 0
        row = check_problem(p,old,compiler('packed'),case,data[length-2],data[length-1],
                            out, f'_len{length}')
        row.update(length=length, start=0, original_terminal_edges=last.edge[ids].tolist())
        results.append(row)
        print(length, row['marked'], row['max_probability_error'],flush=True)
    payload = dict(qiskit=qiskit.__version__, aer=qiskit_aer.__version__, cases=results)
    (out/'aer.json').write_text(json.dumps(payload,indent=2)+'\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=Path('output'))
    folder = ap.parse_args().out
    folder.mkdir(parents=True, exist_ok=True)
    run(folder)
