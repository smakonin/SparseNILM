"""Retrospective circuit control on previously added scores.

Here the host is allowed to visit every candidate and add its two
21-fractional-bit integer terms before search. It could also keep the
minimum during that pass. We charge only the subsequent circuit, which
reads one word and validity and has no reversible adder. This is a
sensitivity check, not an acceleration of preprocessing.
"""
import argparse
import csv
import math
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
import tempfile

import numpy as np

from large_inputs9 import (COHORTS, POLICIES, WIDTHS, STATIC, cap, compress, encode_batch,
                           streams)
from large_law9 import FIELDS, DEFAULT_ROOT, compile_law, costs, library
from large_robustness9 import all_budgets
from large_tables9 import save
from oracle9 import exclude, ladder_cx
from access import unary
from gates import Circuit, execute, mark_less

GROUPS = ('ampds52', 'r1hz')
SIZES = (512, 1024)


def phase(score, f, old):
    """One score word and one validity bit. Compare on the full key at 21."""
    n = len(score)
    q = (n - 1).bit_length()
    if not (2 <= n and 0 <= old < 1 << q and 0 <= f <= 21):
        raise ValueError('Invalid address or precision')
    v = [int(s) >> (21 - f) for s in score]
    w = max(1, max(v).bit_length())
    circuit = Circuit()
    address = circuit.alloc('address', q)
    data = circuit.alloc('score', w)
    valid = circuit.alloc('valid', 1)[0]
    aux = circuit.alloc('scratch', q + w)
    unary(circuit, address, data + (valid,), [x + (1 << w) for x in v], aux)
    inverse = len(circuit.ops)
    if old >= n:
        circuit.gate('z', valid)
    elif f == 21:
        mark_less(circuit, address + data, (v[old] << q) + old, valid, aux)
    else:
        if v[old] + 1 >= 1 << w:
            circuit.gate('z', valid)
        else:
            mark_less(circuit, data, v[old] + 1, valid, aux)
        exclude(circuit, address, old, aux)
    circuit.undo(0, inverse)
    return circuit


def encode(rows, d):
    """Use the existing packed cost model with an identically zero left field.

    A field of zeroes adds no controlled writes. Remove the adder and
    inverse (32 CX equivalents per bit) as the read supplies the sum.
    """
    packed = [(np.zeros_like(v), v, dest, count) for v, dest, count in rows]
    data = encode_batch(packed, d)
    for j, (score, _, _) in enumerate(rows):
        n = len(score)
        ordered = np.sort(score)
        for i, f in enumerate(WIDTHS):
            plane = STATIC + 2*i
            v = ordered >> (21 - f)
            expected = (np.arange(n) if f == 21
                        else np.searchsorted(v, v, side='right') - 1)
            np.testing.assert_array_equal(expected, data[j, plane, :n])
            w = max(1, int(v[-1]).bit_length())
            data[j, plane+1, :d] -= 32*w
            if np.any(data[j, plane+1, :d] <= 0):
                raise ArithmeticError('Nonpositive charge')
    return data


def check_circuits(score, data, group, d, index):
    n = len(score)
    order = np.argsort(score, kind='stable')
    for r in (0, n//2, n-1, n):
        if r >= d:
            continue
        old = n if r == n else int(order[r])
        for i, f in enumerate(WIDTHS):
            c = phase(score, f, old)
            mask = execute(c)
            expected = np.zeros(d, bool)
            if old == n:
                expected[:n] = True
            elif f == 21:
                expected[:n] = ((score < score[old]) |
                                ((score == score[old]) & (np.arange(n) < old)))
            else:
                expected[:n] = (score >> (21-f)) <= (int(score[old]) >> (21-f))
                expected[old] = False
            np.testing.assert_array_equal(expected, mask)
            p = STATIC + 2*i
            cx = c.stats()['cx_equivalent'] + ladder_cx(d.bit_length()-1)
            if (int(mask.sum()), cx) != tuple(data[p:p+2, r]):
                raise ArithmeticError((group, d, index, r, f, cx, data[p+1, r]))
            yield dict(group=group, d=d, index=index, n=n, rank=r, width=f,
                       marks=int(mask.sum()), cx=cx, addresses=d)


def prepare(evidence, group):
    rows = defaultdict(list)
    for _, model, pairs, extract in streams(evidence, group):
        for x, y, count in pairs:
            row = extract(model, x, y)
            if row is None:
                continue
            n = len(row[0])
            if n < 2 or n <= cap(n, 20) + 1:
                continue
            d = 1 << (n-1).bit_length()
            score = compress(row[0], 21) + compress(row[1], 21)
            rows[d].append((np.asarray(score, dtype=np.int64), row[2], int(count)))
    if tuple(sorted(rows)) != SIZES:
        raise ArithmeticError('Different widths')
    counts = sum(len(v) for v in rows.values()), sum(r[-1] for v in rows.values() for r in v)
    if counts != COHORTS[group]:
        raise ArithmeticError((counts, COHORTS[group]))
    inputs, checks = {}, []
    for d in SIZES:
        v = rows[d]
        inputs[d] = np.concatenate([encode(v[i:i+64], d) for i in range(0, len(v), 64)])
        lengths = list(map(lambda x: len(x[0]), v))
        for k in sorted({int(np.argmin(lengths)), int(np.argmax(lengths))}):
            checks.extend(check_circuits(v[k][0], inputs[d][k], group, d, k))
    return inputs, checks


def evaluate(run, inputs, group, jobs, multiplier, bits):
    keys, index = all_budgets(SIZES)
    grids = {'integer': np.array([keys.index(Fraction(f*f)) for f in range(1, 81)]),
             'exhaustive': np.arange(len(keys))}
    results = []
    for name in POLICIES:
        arr = np.zeros((len(FIELDS), len(keys)))
        for d in SIZES:
            period = 2*math.ceil(multiplier*math.sqrt(d))
            cal = costs(run, inputs[d], name, index[d]+1, period=period, bits=bits, jobs=jobs)
            arr += np.stack([cal[field] for field in FIELDS])
        if name == 'fixed21':
            limits = arr[:2, keys.index(Fraction(400))].copy()
        for grid, positions in grids.items():
            risk = np.max(arr[:2, positions]/limits[:, None], axis=0)
            eligible = np.flatnonzero(risk <= 1)
            pos = int(eligible[0]) if len(eligible) else len(positions)-1
            j = positions[pos]
            if len(eligible) and arr[4, j] > arr[4, positions[eligible]].min()*(1+2e-7):
                raise ArithmeticError('Cost ordering')
            results.append(dict(group=group, grid=grid, bits=bits, policy=name,
                                configs=len(positions), feasible=int(bool(len(eligible))),
                                upper_squared=str(keys[j]),
                                budgets=' '.join(f'{d}={index[d][j]+1}' for d in SIZES),
                                risk_ratio=risk[pos], earlier_min_ratio=risk[:pos].min(),
                                limit_address=limits[0], limit_joint=limits[1],
                                address=arr[0,j], joint=arr[1,j], cx=arr[4,j], reads=arr[3,j]))
        print(group, bits, name, results[-2]['upper_squared'], round(results[-2]['cx']), flush=True)
    return results


def validate(rows, report):
    """Require the fixed algorithm to reproduce the original search law."""
    expected = {}
    for fn, grid in [('policies', 'integer'), ('budget_vectors', 'exhaustive')]:
        with (report/(fn+'.csv')).open(newline='') as h:
            for r in csv.DictReader(h):
                if (r['policy'] == 'fixed21' and r['group'] in GROUPS and
                    r.get('grid', grid) == grid and r.get('reference', '20') == '20'):
                    expected[r['group'], grid] = r
    paired = {(r['group'], r['grid'], r['policy'], r['bits']): r for r in rows}
    if len(paired) != len(rows) or len(rows) != 4*len(POLICIES)*len(GROUPS):
        raise ArithmeticError('Incomplete sensitivity')
    for (group, grid, name, bits), r in paired.items():
        if name == 'fixed21':
            if r['upper_squared'] != '400':
                raise ArithmeticError('Fixed search')
            if bits == (46 if grid == 'integer' else 24):
                ref = expected[group, grid]
                for k in ('address', 'joint', 'reads'):
                    if not math.isclose(r[k], float(ref[k]), rel_tol=1e-9, abs_tol=1e-12):
                        raise ArithmeticError((group, grid, k, r[k], ref[k]))
        if bits != 46:
            continue
        other = paired[group, grid, name, 24]
        # At one nearly binding limit we use a separate, direct calculation.
        # Keep both raw answers, so the discrepancy is visible in the CSV.
        if (group, grid, name) == ('r1hz', 'exhaustive', 'hold4'):
            print('Check the held four-bit boundary with verify_word9.py.',
                  r['budgets'], other['budgets'], flush=True)
            for entry in (r, other):
                if not entry['feasible'] or entry['earlier_min_ratio'] <= 1 or entry['risk_ratio'] > 1:
                    raise ArithmeticError('Invalid boundary record')
            continue
        for k in ('configs', 'feasible', 'upper_squared', 'budgets'):
            if r[k] != other[k]:
                raise ArithmeticError((group, grid, name, k))
        margin = r['earlier_min_ratio'] - 1
        if name != 'fixed21':
            margin = min(margin, abs(1-r['risk_ratio']))
        for k in ('risk_ratio', 'earlier_min_ratio'):
            if abs(r[k]-other[k]) >= margin:
                raise ArithmeticError(('Borderline choice', group, grid, name, k))
        for k in ('reads', 'cx'):
            if abs(r[k]/other[k]-1) > 2e-5:
                raise ArithmeticError((group, grid, name, k))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, default=Path('evidence'))
    parser.add_argument('--out', type=Path, default=DEFAULT_ROOT/'report')
    parser.add_argument('--library', type=Path)
    parser.add_argument('--reference', type=Path, help='Two-word output tables (default evidence/large)')
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows, circuits = [], []
    with tempfile.TemporaryDirectory() as tmp:
        run = library(args.library or compile_law(Path(tmp)/'large_law.so'))
        for group in GROUPS:
            inputs, checks = prepare(args.evidence, group)
            circuits.extend(checks)
            for multiplier, bits in ((160, 46), (96, 24)):
                rows.extend(evaluate(run, inputs, group, args.jobs, multiplier, bits))
            del inputs
    validate(rows, args.reference or args.evidence/'large')
    save(args.out/'one_word.csv', rows)
    save(args.out/'one_word_circuits.csv', circuits)
    print('Checked', len(rows), 'rows and', len(circuits), 'circuits.')


if __name__ == '__main__':
    main()
