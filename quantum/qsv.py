"""SparseNILM pair scoring and ideal, budgeted quantum maximum finding.

Only NumPy is needed. The search operates on incoming edges to states emitting
the current symbol. A zero score or a padded address is never a valid answer.
"""
from dataclasses import dataclass
import gzip
import json
import math
from pathlib import Path

import numpy as np


def padded_size(n):
    if n < 0:
        raise ValueError('Negative list size')
    return 1 << (max(1, int(n)) - 1).bit_length()


@dataclass(frozen=True)
class Edges:
    source: np.ndarray       # compact index into the observed state map
    destination: np.ndarray  # original SparseNILM state ID, potentially > 2**32
    transition: np.ndarray
    emission: np.ndarray

    def __len__(self):
        return len(self.source)


EMPTY = Edges(np.empty(0, np.int32), np.empty(0, np.int64), np.empty(0), np.empty(0))


def entries(vector):
    if vector is not None:
        if vector['indexing'] != 1 or not vector['normalized']:
            raise ValueError('Expected a normalized hashed SparseNILM vector')
        yield from (entry for entry in vector['values'] if entry is not None)


def model_bytes(path):
    path = Path(path)
    if path.suffix == '.gz':
        with gzip.open(path, 'rb') as f:
            return f.read()
    return path.read_bytes()


def read_model(path):
    model, = json.loads(model_bytes(path))
    return model


class SparseModel:
    """One frozen model. No previous/current pair answers are stored."""

    def __init__(self, path):
        model = read_model(path)
        if model['A']['indexing'] != 1 or model['B']['indexing'] != 2:
            raise ValueError('Expected hashed transitions and direct emission columns')
        self.labels = model['labels']
        self.radices = model['Km']
        self.K = int(model['K'])
        prior = dict(entries(model['P0']))
        self.states = np.array(list(prior), np.int64)
        compact = {state: k for k, state in enumerate(prior)}
        incoming = {item[0]: list(entries(item[1])) for item in model['A']['vectors'] if item}
        self.left, self.edges = {}, {}
        self.transitions = sum(map(len, incoming.values()))
        for y, col in enumerate(model['B']['vectors']):
            if not col:
                continue
            seen = list(entries(col))
            ids = np.array([compact[i] for i, _ in seen], dtype=np.int32)
            weights = np.array([prior[i] * b for i, b in seen], dtype=np.float64)
            self.left[y] = ids, weights
            src, dst, trans, emit = [], [], [], []
            for dest, b in seen:  # maintain the reference decoder's tie order
                for i, a in incoming.get(dest, ()):
                    src.append(compact[i])
                    dst.append(dest)
                    trans.append(a)
                    emit.append(b)
            self.edges[y] = Edges(np.array(src, np.int32), np.array(dst, np.int64),
                                  np.array(trans, np.float64), np.array(emit, np.float64))

    def score(self, previous, current):
        """Materialize scores on the host for simulation only. No pruning by previous."""
        e = self.edges.get(current, EMPTY)
        left = np.zeros(len(self.states))
        if previous in self.left:
            ids, values = self.left[previous]
            left[ids] = values
        scores = (left[e.source] * e.transition) * e.emission
        return e, scores

    def address(self, current, index):
        e = self.edges[current]
        return int(self.states[e.source[index]]), int(e.destination[index])

    @property
    def index_bytes(self):
        return (self.states.nbytes + sum(i.nbytes + v.nbytes for i, v in self.left.values())
                + sum(e.source.nbytes + e.destination.nbytes + e.transition.nbytes
                      + e.emission.nbytes for e in self.edges.values()))


def statevector(mask, steps):
    """Literal real amplitudes after phase flips and inversion about the mean."""
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 1 or len(mask) != padded_size(len(mask)) or steps < 0:
        raise ValueError('Expected a nonempty power-of-two register and nonnegative steps')
    psi = np.full(mask.size, 1.0 / math.sqrt(mask.size))
    for _ in range(steps):
        psi[mask] *= -1.0
        psi = 2.0 * psi.mean() - psi
    return psi


def marked_probability(count, width, steps):
    """Born probability in the uniform marked/unmarked subspaces."""
    theta = np.arcsin(np.sqrt(np.asarray(count) / width))
    return np.sin((2 * np.asarray(steps) + 1) * theta) ** 2


def padded_rows(scores):
    scores = np.asarray(scores, dtype=float)
    if (scores.ndim != 2 or not scores.shape[0] or np.any(scores < 0)
            or not np.all(np.isfinite(scores))):
        raise ValueError('Expected rows of finite nonnegative scores')
    return np.pad(scores, ((0, 0), (0, padded_size(scores.shape[1]) - scores.shape[1])))


class VectorOracle:
    """Direct state-vector backend for small experiments and validation."""

    def __init__(self, scores):
        self.scores = padded_rows(scores)
        self.size, self.width = self.scores.shape

    def sample(self, row, incumbent, steps, rng):
        choices = np.empty(len(row), dtype=np.int32)
        addresses = np.arange(self.width)
        for k, (r, old, j) in enumerate(zip(row, incumbent, steps, strict=True)):
            w = self.scores[r]
            mask = (w > w[old]) | ((w > 0) & (w == w[old]) & (addresses < old))
            psi = statevector(mask, int(j))
            prob = psi * psi
            choices[k] = rng.choice(self.width, p=prob / prob.sum())
        return choices

    def better(self, row, candidate, old):
        new_score = self.scores[row, candidate]
        old_score = self.scores[row, old]
        return ((new_score > old_score) |
                ((new_score > 0) & (new_score == old_score) & (candidate < old)))


class AnalyticOracle(VectorOracle):
    """Exact two-subspace sampling, with simulator-private order statistics.

    Sorting is CPU simulation overhead. Only measured addresses and the results
    of their comparisons are available to the search policy.
    """
    def __init__(self, scores):
        super().__init__(scores)
        self.order = np.argsort(-self.scores, axis=1, kind='stable').astype(np.int32)
        self.counts = np.empty_like(self.order)
        np.put_along_axis(self.counts, self.order, np.arange(self.width)[None, :], axis=1)
        # Invalid/padded addresses are equally bad, even when their indices differ.
        np.minimum(self.counts, np.count_nonzero(self.scores, axis=1)[:, None], out=self.counts)

    def sample(self, row, incumbent, steps, rng):
        count = self.counts[row, incumbent]
        p = marked_probability(count, self.width, steps)
        marked = rng.random(len(row)) < p
        start = np.where(marked, 0, count)
        span = np.where(marked, count, self.width - count)
        # Conditional on a subspace, all its addresses are equiprobable.
        rank = start + (rng.random(len(row)) * span).astype(np.int32)
        return self.order[row, rank]


@dataclass(frozen=True)
class Snapshot:
    budget: int
    address: np.ndarray
    phases: np.ndarray
    checks: np.ndarray

    @property
    def queries(self):
        return self.phases + self.checks


def search(oracle, trials, budgets, rng, trace=None):
    """Dürr–Høyer style threshold updates with an unknown-count BBHT search.

    Return coupled fixed-budget observations. A round that does not fit in a
    budget contributes no work or output at that checkpoint. No early exit
    when the true maximum is reached, as the policy cannot know that.
    """
    budgets = list(budgets)
    if (trials < 1 or not budgets or any(int(x) != x or x < 1 for x in budgets)
            or budgets != sorted(set(budgets))):
        raise ValueError('Positive trials and strictly increasing positive integer budgets required')
    if trace is not None and oracle.size * trials != 1:
        raise ValueError('Trace one trajectory at a time')
    rows = np.repeat(np.arange(oracle.size, dtype=np.int32), trials)
    size = len(rows)
    width = oracle.width
    best = rng.integers(width, size=size, dtype=np.int32)
    phases = np.zeros(size, np.int32)
    checks = np.ones(size, np.int32)
    growth = np.ones(size)
    cap = math.sqrt(width)
    if trace is not None:
        trace.append((1, 0, int(best[0]), int(best[0])))
    # Choose round lengths before seeing any sampled outcome. Preserve a
    # pending draw across checkpoints so smaller budgets are true prefixes.
    steps = np.zeros(size, np.int32)  # m = 1
    output = []
    shape = (oracle.size, trials)
    for limit in budgets:
        while width > 1:
            active = np.flatnonzero(phases + checks + steps + 1 <= limit)
            if not len(active):
                break
            r, old, j = rows[active], best[active], steps[active]
            draw = oracle.sample(r, old, j, rng)
            improve = oracle.better(r, draw, old)
            best[active] = np.where(improve, draw, old)
            checks[active] += 1
            phases[active] += j
            m = np.where(improve, 1.0, np.minimum(cap, growth[active] * 1.2))
            growth[active] = m
            steps[active] = (rng.random(len(active)) * np.ceil(m)).astype(np.int32)
            if trace is not None:
                trace.append((int(checks[0] + phases[0]), int(j[0]), int(draw[0]), int(best[0])))
        output.append(Snapshot(int(limit), *(a.copy().reshape(shape) for a in (best, phases, checks))))
    return output
