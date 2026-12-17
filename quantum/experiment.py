"""Run the prespecified Stage 2 simulation on the ten frozen model/stream cases."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

from qsv import SparseModel, AnalyticOracle, model_bytes, padded_size, search
from reference import classical_results, reference_digest

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / 'inputs'
FACTORS = (1, 2, 4, 8, 16, 32)
PRIMARY = 16
SEED = 20261217
TRIALS = 128
BLOCK = 128


def records(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_case(case):
    item = json.loads((INPUT / 'manifest.json').read_text())['cases'][case]
    path = INPUT / (case + '.json.gz')
    stream = INPUT / (case.split('_')[0] + '.csv')
    if hashlib.sha256(model_bytes(path)).hexdigest() != item['model_sha256']:
        raise ValueError(f'Input model changed: {path.name}')
    if hashlib.sha256(stream.read_bytes()).hexdigest() != item['pairs_sha256']:
        raise ValueError(f'Input frequencies changed: {stream.name}')
    pairs = [tuple(map(int, r.values())) for r in records(stream)]
    if len(pairs) != item['distinct'] or sum(f for _, _, f in pairs) != item['pairs']:
        raise ValueError(case)
    ref = classical_results(path, pairs)
    if reference_digest(ref) != item['reference_sha256']:
        raise ValueError(f'Classical decoder differs from the original reference for {case}')
    start = perf_counter()
    model = SparseModel(path)
    return model, pairs, ref, perf_counter() - start


def random_hit(edges, target_count, budget):
    """Exact hit probability for sampling unpadded edges without replacement."""
    if target_count < 1:
        return 0.0
    if budget > edges - target_count:
        return 1.0
    return 1 - math.prod((edges - budget - i) / (edges - i) for i in range(target_count))


def validate_pair(model, pair, ref, scores):
    x, y, _ = pair
    edges = model.edges[y]
    peak = scores.max(initial=0.0)
    ok = scores > 0
    targets = (scores == peak) & ok
    dest = edges.destination[targets]
    first = int(dest[0]) if len(dest) else 0
    tied = np.any(dest != first)
    # Require bit-for-bit float agreement with the original decoder.
    actual = (peak, first, int(ok.sum()), len(edges), int(tied))
    expected = (float(ref['best']), *(int(ref[k]) for k in ('k', 'scores', 'edges', 'ties')))
    if actual != expected:
        raise ValueError(f'Edge objective mismatch at {(x, y)}: {actual} vs {expected}')
    return int(np.count_nonzero(dest == first))


def run_case(args):
    case, trials, seed, out = args
    start = perf_counter()
    model, pairs, ref, load_time = read_case(case)
    bands = defaultdict(list)
    for index, (_, y, _) in enumerate(pairs):
        bands[padded_size(len(model.edges[y]))].append(index)
    n, b = len(pairs), len(FACTORS)
    fields = ('exact', 'optimal', 'state', 'abstain', 'phases', 'checks')
    sums = {k: np.zeros((n, b), dtype=np.int64) for k in fields}
    runs = np.zeros((b, trials), dtype=np.int64)
    freq = np.array([p[2] for p in pairs], dtype=np.int64)
    edge_counts = np.array([len(model.edges[y]) for x, y, f in pairs])
    valid = np.array([int(r['scores']) for r in ref])
    support = valid > 0
    classical = np.zeros((n, b))
    budgets = np.zeros((n, b), np.int32)
    timings = defaultdict(float)
    for width, indices in sorted(bands.items()):
        limits = [math.ceil(f * math.sqrt(width)) for f in FACTORS]
        for offset in range(0, len(indices), BLOCK):
            ix = np.array(indices[offset:offset + BLOCK])
            rng = np.random.default_rng([seed, int(case[-2:]),
                                         int(case.startswith('week')), width, offset])
            t = perf_counter()
            table = np.zeros((len(ix), width))
            dest = np.full(table.shape, -1, dtype=np.int64)
            for r, i in enumerate(ix):
                x, y, _ = pairs[i]
                e, w = model.score(x, y)
                table[r, :len(w)] = w
                dest[r, :len(w)] = e.destination
            timings['materialize_s'] += perf_counter() - t
            t = perf_counter()
            oracle = AnalyticOracle(table)
            timings['oracle_setup_s'] += perf_counter() - t
            t = perf_counter()
            outcomes = search(oracle, trials, limits, rng)
            timings['search_s'] += perf_counter() - t
            # Evaluate only after the search. No answer, tie flag, reference
            # score, or reference count is passed to the controller.
            t = perf_counter()
            budgets[ix] = limits
            for r, i in enumerate(ix):
                targets = validate_pair(model, pairs[i], ref[i], table[r, :edge_counts[i]])
                classical[i] = [random_hit(int(edge_counts[i]), targets, limit) for limit in limits]
            truth = np.array([int(ref[i]['k']) for i in ix])[:, None]
            maximum = np.array([float(ref[i]['best']) for i in ix])[:, None]
            previous = np.zeros((len(ix), trials))
            rows = np.arange(len(ix))[:, None]
            for a, snap in enumerate(outcomes):
                score = table[rows, snap.address]
                if np.any(snap.queries > snap.budget) or np.any(score < previous) or np.any(score > maximum):
                    raise ArithmeticError('Budget or monotonicity violation')
                previous = score
                state = (score > 0) & (dest[rows, snap.address] == truth)
                optimal = (score == maximum) & (score > 0)
                exact = state & optimal
                for name, values in zip(fields, (exact, optimal, state, score == 0, snap.phases, snap.checks)):
                    sums[name][ix, a] = values.sum(axis=1)
                runs[a] += (freq[ix, None] * exact).sum(axis=0)
            timings['evaluate_s'] += perf_counter() - t
    if np.any(sums['abstain'][~support] != trials):
        raise AssertionError('Positive prediction on an unsupported input')
    good_freq = freq * support
    def mean(values, weights=freq):
        return float(np.average(values, weights=weights))
    def rate(key, a):
        return mean(sums[key][:, a], good_freq) / trials
    def work(key, a):
        return mean(sums[key][:, a]) / trials
    times = dict(model_load_index_s=load_time, **timings, total_s=perf_counter() - start)
    detail = []
    for i, (x, y, f) in enumerate(pairs):
        row = dict(prev_y=x, curr_y=y, frequency=f, edges=edge_counts[i],
                   register=padded_size(edge_counts[i]), valid=valid[i], tied=ref[i]['ties'],
                   destination=ref[i]['k'] if support[i] else '', best=ref[i]['best'], trials=trials)
        for a, factor in enumerate(FACTORS):
            row[f'exact_{factor}'] = int(sums['exact'][i, a])
        for name in fields[1:]:
            row[f'{name}_{PRIMARY}'] = int(sums[name][i, FACTORS.index(PRIMARY)])
        detail.append(row)
    save(out / f'{case}_pairs.csv', detail)
    save(out / f'{case}_runs.csv', [
        dict(trial=j, supported=int(good_freq.sum()),
             **{f'exact_{f}': int(runs[a, j]) for a, f in enumerate(FACTORS)}) for j in range(trials)])
    summary = []
    for a, factor in enumerate(FACTORS):
        per_run = runs[a] / good_freq.sum()
        if not np.isclose(per_run.mean(), rate('exact', a)):
            raise AssertionError('Frequency check failed')
        phases, checks = work('phases', a), work('checks', a)
        winner = sums['exact'][support, a]
        summary.append(dict(case=case, factor=factor, seed=seed, trials=trials,
            pairs=int(freq.sum()), distinct=n, supported=int(good_freq.sum()),
            unsupported=int(freq[~support].sum()), unsupported_unique=int((~support).sum()),
            tied_pairs=int(sum(int(r['ties']) * f for r, f in zip(ref, freq))),
            strict=rate('exact', a), score=rate('optimal', a), state=rate('state', a),
            false_abstain=rate('abstain', a), strict_unique=float(winner.mean()) / trials,
            min_pair=float(winner.min()) / trials, failing_pairs=int(np.sum(winner < trials)),
            run_sd=float(per_run.std(ddof=1)), mc_se=float(per_run.std(ddof=1) / np.sqrt(trials)),
            run_p05=float(np.quantile(per_run, .05)), run_p95=float(np.quantile(per_run, .95)),
            classical_random=mean(classical[:, a], good_freq), mean_edges=mean(edge_counts),
            mean_valid=mean(valid), max_edges=int(edge_counts.max()), max_index_qubits=max(bands).bit_length()-1,
            mean_budget=mean(budgets[:, a]), mean_phases=phases, mean_checks=checks,
            mean_queries=phases + checks, mean_score_proxy=2 * phases + checks,
            cold_query_total=float((sums['phases'][:, a] + sums['checks'][:, a]).sum()) / trials,
            cold_valid_total=int(valid.sum()), index_bytes=model.index_bytes,
            index_records=sum(map(len, model.edges.values())), states=model.K, observed=len(model.states)))
    save(out / f'{case}_summary.csv', summary)
    (out / f'{case}_timing.json').write_text(json.dumps(times, indent=2) + '\n')
    print(case, 'validated', n, 'pairs in', round(times['total_s'], 2), 's', flush=True)
    return summary


def main():
    cases = list(json.loads((INPUT / 'manifest.json').read_text())['cases'])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', nargs='+', choices=cases, default=cases)
    parser.add_argument('--trials', type=int, default=TRIALS)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--out', type=Path, default=ROOT / 'rerun')
    args = parser.parse_args()
    if args.trials < 2 or args.jobs < 1 or args.seed < 0 or len(set(args.cases)) != len(args.cases):
        parser.error('Use unique cases, at least two trials, a positive job count and nonnegative seed')
    args.out.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    tasks = [(c, args.trials, args.seed, args.out) for c in args.cases]
    if args.jobs == 1:
        blocks = list(map(run_case, tasks))
    else:
        with ProcessPoolExecutor(args.jobs) as pool:
            blocks = list(pool.map(run_case, tasks))
    rows = [r for block in blocks for r in block]
    save(args.out / 'summary.csv', rows)
    save(args.out / 'primary.csv', [r for r in rows if r['factor'] == PRIMARY])
    print(f'Primary budget ({PRIMARY} times the square root of the register size)')
    for row in rows:
        if row['factor'] == PRIMARY:
            print(f"{row['case']:8s}  score and state agreement {row['strict']:.6%}, "
                  f"{row['unsupported']} unsupported readings")
    print(f'Full results in {args.out}')
    meta = dict(python=platform.python_version(), numpy=np.__version__, platform=platform.platform(),
                trials=args.trials, seed=args.seed, budgets=FACTORS, primary=PRIMARY, jobs=args.jobs,
                cases=args.cases, block_size=BLOCK, elapsed_s=perf_counter() - start,
                hashes={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                        for name in ['inputs/manifest.json', 'experiment.py', 'qsv.py', 'reference.py', 'PROTOCOL.md']})
    (args.out / 'run.json').write_text(json.dumps(meta, indent=2) + '\n')


if __name__ == '__main__':
    main()
