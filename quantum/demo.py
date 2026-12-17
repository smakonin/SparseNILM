"""Inspect one SparseNILM search, using tenths of an ampere for both observations."""
import argparse
import csv
import math
from pathlib import Path
import numpy as np

from qsv import SparseModel, AnalyticOracle, VectorOracle, search

HERE = Path(__file__).resolve().parent


def unpack(k, radices):
    result = []
    for radix in reversed(radices):
        k, digit = divmod(k, radix)
        result.append(digit)
    if k:
        raise ValueError('State ID out of range')
    return result[::-1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case', default='week_19', help='paper or week and 02,05,10,15,19, e.g. week_19')
    p.add_argument('--model', type=Path, help='alternative one-fold SparseNILM JSON')
    p.add_argument('--pair', nargs=2, type=int, default=(58, 60), metavar=('PREV', 'CURR'))
    p.add_argument('--backend', choices=['vector', 'analytic'], default='vector')
    p.add_argument('--factor', type=int, default=16)
    p.add_argument('--seed', type=int, default=20261217)
    p.add_argument('--trace', type=Path, help='save measured search history to a CSV')
    args = p.parse_args()
    if args.factor < 1 or min(args.pair) < 0 or args.seed < 0:
        p.error('Use nonnegative readings and seed, and a positive factor')
    path = args.model or HERE / 'inputs' / (args.case + '.json.gz')
    if not path.is_file():
        p.error('No model at ' + str(path))
    model = SparseModel(path)
    x, y = args.pair
    edges, scores = model.score(x, y)
    print(f'{path.name}   {x/10:g} A to {y/10:g} A')
    print(f'{model.K:,} states, {len(edges):,} incoming edges, {np.count_nonzero(scores):,} positive scores')
    if not len(edges):
        print('No incoming edges for this reading. Abstain without a search.')
        return
    oracle = (VectorOracle if args.backend == 'vector' else AnalyticOracle)(scores[None, :])
    print(f'{args.backend} simulation, {oracle.width:,} addresses, {oracle.width.bit_length()-1} index qubits')
    trace = []
    limit = math.ceil(args.factor * math.sqrt(oracle.width))
    result, = search(oracle, 1, [limit], np.random.default_rng(args.seed), trace)
    print(f'{int(result.phases[0,0])} phase calls + {int(result.checks[0,0])} checks, budget {limit}')
    if args.trace:
        with args.trace.open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['queries', 'iterations', 'measured_address', 'incumbent_address',
                             'incumbent_score', 'incumbent_destination'])
            for queries, j, draw, old in trace:
                score = oracle.scores[0, old]
                writer.writerow([queries, j, draw, old, score, edges.destination[old] if score else ''])
    idx = int(result.address[0, 0])
    score = oracle.scores[0, idx]
    if score == 0:
        print('Search abstained. No positive score measured.')
    else:
        src, dst = model.address(y, idx)
        print(f'Selected transition {src} -> {dst}, joint score {score:.12g}')
        digits = unpack(dst, model.radices)
        print('State bins:', ' '.join(f'{name}={d}' for name, d in zip(model.labels, digits)))
    # Exhaustive check is deliberately downstream and excluded from the search budget.
    best = int(np.argmax(scores))
    if scores[best] == 0:
        print('Exhaustive check confirmed no supported transition.')
    else:
        target = int(edges.destination[best])
        print(f'Exhaustive reference destination {target}, score {scores[best]:.12g}')
        success = score == scores[best] and int(edges.destination[idx]) == target
        print('Maximum and destination match.' if success else 'Miss at this budget.')


if __name__ == '__main__':
    main()
