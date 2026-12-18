"""Full-stream numerical audit. Only host integer arithmetic is used here."""
import argparse
import csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from encoding import CASES, ROOT, Spec, load

SPECS = ([Spec('log', f, g) for g in [0, 8] for f in (4, 8, 12, 16, 20, 24, 32)]
         + [Spec('product', f, 0) for f in (8, 12, 16, 20, 24, 32, 40)])


def sweep(case):
    model, n = load(case)
    with (ROOT / 'inputs' / (case.split('_')[0] + '.csv')).open() as f:
        pairs = [tuple(map(int, row.values())) for row in csv.DictReader(f)]
    # Make the independent factors once per observed symbol.
    left = {x: (ids, np.stack([spec.encode(w, np.empty(0), n)[0] for spec in SPECS]))
            for x, (ids, w) in model.left.items()}
    frac = np.array([s.guard for s in SPECS], np.int64)[:, None]
    nlog = sum(s.mode == 'log' for s in SPECS)
    totals = np.zeros((len(SPECS), 6), dtype=np.int64)
    by_y = {}
    unsupported = 0
    for x, y, freq in pairs:
        by_y.setdefault(y, []).append((x, freq))
    for y, items in by_y.items():
        e = model.edges[y]
        right = np.stack([spec.encode(np.empty(0), e.transition * e.emission, n)[1] for spec in SPECS])
        for x, freq in items:
            _, p = model.score(x, y)
            keep = p > 0
            if not keep.any():
                unsupported += freq
                continue
            scores, dst = p[keep], e.destination[keep]
            win = scores.argmax()
            ids, codes = left[x]
            order = np.argsort(ids)
            a = codes[:, order[np.searchsorted(ids[order], e.source[keep])]]
            b = right[:, keep]
            costs = np.empty_like(a)
            costs[:nlog] = (a[:nlog] + b[:nlog]) >> frac[:nlog]
            costs[nlog:] = -a[nlog:] * b[nlog:]
            chose = costs.argmin(axis=1)
            best = costs.min(axis=1, keepdims=True)
            index_bad = chose != win
            score_bad = scores[chose] != scores[win]
            state_bad = dst[chose] != dst[win]
            false_ties = ((costs == best) & (scores != scores[win])).any(axis=1)
            split_ties = ((costs != costs[:, win, None]) & (scores == scores[win])).any(axis=1)
            totals += freq * np.array([index_bad, score_bad, state_bad, score_bad | state_bad,
                                       false_ties, split_ties]).T
    keys = ['changed_edge', 'score_miss', 'state_miss', 'strict_miss', 'top_includes_lower', 'split_true_top']
    return [dict(case=case, encoding=spec.name, pairs=sum(p[2] for p in pairs),
                 unsupported=unsupported, **dict(zip(keys, counts)))
            for spec, counts in zip(SPECS, totals)]


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=Path('precision.csv'))
    ap.add_argument('--jobs', type=int, default=1)
    args = ap.parse_args()
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = [r for group in pool.map(sweep, CASES) for r in group]
    with args.out.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for spec in SPECS:
        print(spec.name, 'score or state misses', sum(r['strict_miss'] for r in rows if r['encoding']==spec.name))
