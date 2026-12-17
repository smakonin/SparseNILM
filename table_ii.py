"""Run selected Table II rows sequentially, using the bundled AMPds R1 data."""
import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
LOADS = 'BME CDE CWE DWE FGE FRE GRE HPE OFE TVE WOE B1E B2E DNE EBE EQE HTE UTE UNE'.split()
DATA = 'AMPdsR1_1min_A'


def invoke(script, name, *args):
    log = ROOT / 'logs' / (name + '.log')
    print(f'Running {script} for {name}. See {log}', flush=True)
    with log.open('w', encoding='utf-8') as output:
        result = subprocess.run([sys.executable, '-u', script, name, *args],
                                cwd=ROOT, stdout=output, stderr=subprocess.STDOUT,
                                encoding='utf-8', env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
    if result.returncode:
        raise SystemExit(f'{script} failed. See {log}')
    lines = log.read_text(encoding='utf-8').splitlines()
    start = next(i for i, s in enumerate(lines) if s.startswith(('Model DB,', 'Test ID,Run Date,')))
    return next(csv.DictReader(lines[start:start+2]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('loads', type=int, nargs='*', default=[2], help='load counts from 1 to 19')
    parser.add_argument('--all', action='store_true', help='run all 19 rows (slow)')
    parser.add_argument('--basic', action='store_true', help='also run eight dense decodes per row, up to seven loads')
    parser.add_argument('--batch-build', action='store_true',
                        help='collect counts before building hash tables to reduce training time')
    parser.add_argument('--legacy-ties', action='store_true',
                        help='resolve equal sparse scores in CPython 3.4 iteration order')
    args = parser.parse_args()
    rows = range(1, 20) if args.all else args.loads
    if any(n < 1 or n > 19 for n in rows):
        parser.error('Load counts must be between 1 and 19.')
    for folder in ('logs', 'models'):
        (ROOT / folder).mkdir(exist_ok=True)
    for n in rows:
        key = f'BigO_L{n:02}'
        options = ['--batch-build'] if args.batch_build else []
        model = invoke('train_SSHMM.py', key, DATA, '10', '200', 'noisy', '4', '1',
                       ','.join(LOADS[:n]), *options)
        test = invoke('test_Algorithm.py', 'sVa_'+key, key, DATA, '10', 'A', 'noisy', '52000', 'SparseViterbi',
                      *(['--legacy-ties'] if args.legacy_ties else []))
        tests = int(test['Tests'])
        if tests != 52000:
            raise SystemExit(f'Expected 52000 tests, found {tests}')
        print(f"{n} loads, {int(float(model['Super-States'])):,} super-states")
        for matrix in ('P0', 'A', 'B'):
            print(f"{matrix} has {int(float(model[matrix+' Non-Zero'])):,} nonzero entries in {model[matrix+' Slots']} slots")
        print(f"Mean initialization steps {int(test['Actual Calc Vp1'])/tests:.3f}")
        print(f"Mean recursion steps {int(test['Actual Calc Vp2'])/tests:.3f}")
        print(f"Sparse time {1000*float(test['Disagg Time']):.6f} ms per reading", flush=True)
        if args.basic and n <= 7:
            basic = invoke('test_Algorithm.py', 'bVa_'+key, key, DATA, '10', 'A', 'noisy', '8', 'Viterbi')
            print(f"Basic time {1000*float(basic['Disagg Time']):.6f} ms per reading", flush=True)


if __name__ == '__main__':
    main()
