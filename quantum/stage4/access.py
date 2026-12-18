"""Exact Stage 3 read replacements and optional classical candidate reductions."""
from dataclasses import dataclass
from functools import partial
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'stage3'))
from encoding import CASES, Problem, Spec, load, prepare
from gates import compile_oracle


def unary(c, address, data, table, tmp):
    """XOR one word, sharing sibling controls and common data bits.

    Each node stores the AND and OR of all descendant words. Common 1s
    are emitted once. Missing addresses are zero. A child indicator is
    computed once, toggled into its sibling and then fully uncomputed.
    """
    size = 1 << len(address)
    rows = list(map(int, table))
    if len(rows) > size or any(w < 0 or w.bit_length() > len(data) for w in rows):
        raise ValueError('ROM overflow')
    if len(tmp) < len(address) - 1:
        raise ValueError('Insufficient decoder workspace')
    both = [0] * size + rows + [0] * (size - len(rows))
    either = both.copy()
    for k in range(size-1, 0, -1):
        both[k] = both[2*k] & both[2*k+1]
        either[k] = either[2*k] | either[2*k+1]

    def visit(k, depth, flag, done):
        common = both[k] & ~done
        while common:
            bit = common & -common
            wire = data[bit.bit_length()-1]
            if flag is None:
                c.gate('x', wire)
            else:
                c.gate('cx', flag, wire)
            common ^= bit
        done = both[k]
        if either[k] == done:
            return
        high, low = 2*k+1, 2*k
        q = address[-1-depth]
        if flag is None:
            visit(high, depth+1, q, done)
            if either[low] != done:
                c.gate('x', q)
                visit(low, depth+1, q, done)
                c.gate('x', q)
            return
        t = tmp[depth-1]
        if either[high] == done:
            c.gate('x', q)
            c.gate('ccx', flag, q, t)
            visit(low, depth+1, t, done)
            c.gate('ccx', flag, q, t)
            c.gate('x', q)
            return
        c.gate('ccx', flag, q, t)
        visit(high, depth+1, t, done)
        if either[low] != done:
            c.gate('cx', flag, t)
            visit(low, depth+1, t, done)
            c.gate('cx', flag, t)
        c.gate('ccx', flag, q, t)

    visit(1, 0, None, 0)


def block4(c, address, data, table, tmp):
    """Load up to four words per row, routing one with controlled swaps.

    The three extra words live through scoring. compile_oracle reverses
    the route and the read after phase marking or copying the score.
    """
    if len(table) > 1 << len(address):
        raise ValueError('ROM overflow')
    step = min(2, len(address))
    count = 1 << step
    width = len(data)
    if any(int(w) < 0 or int(w).bit_length() > width for w in table):
        raise ValueError('Word overflow')
    bank = data + c.alloc('bank', width*(count-1))
    rows = [sum(int(w) << (width*j) for j, w in enumerate(table[i:i+count]))
            for i in range(0, len(table), count)]
    unary(c, address[step:], bank, rows, tmp)
    for bit, control in enumerate(address[:step]):
        stride = 1 << bit
        for base in range(0, count, 2*stride):
            for j in range(width):
                a, b = bank[base*width+j], bank[(base+stride)*width+j]
                c.gate('cx', a, b)
                c.gate('ccx', control, b, a)
                c.gate('cx', a, b)


METHODS = ('stage3', 'unary', 'packed', 'block4', 'support', 'source', 'group', 'frontier')
FIXED = METHODS[:4]
REDUCED = METHODS[4:]


def compiler(method):
    if method not in METHODS:
        raise ValueError(method)
    if method == 'stage3':
        return compile_oracle
    read = block4 if method == 'block4' else unary
    return partial(compile_oracle, reader=read, packed=method != 'unary')


def near_minimum(right, keys, unit):
    """Keep all entries that could tie the minimum after dropping guard bits."""
    if not len(right):
        return np.empty(0, np.int64)
    best = np.full(int(keys.max())+1, np.iinfo(np.int64).max, np.int64)
    np.minimum.at(best, keys, right)
    return np.flatnonzero(right - best[keys] < unit)


def reduce_ids(p, method, by_source=None):
    """Return original addresses in increasing order. No joint scores or thresholds."""
    if method in FIXED:
        return np.arange(len(p.source))
    if method not in REDUCED or p.spec.mode != 'log':
        raise ValueError('Reduction requires log mode and a known method')
    if method == 'support':
        return np.flatnonzero(p.present[p.source])
    unit = 1 << p.spec.guard
    if by_source is None:
        by_source = near_minimum(p.right, p.source, unit)
    ids = by_source[p.present[p.source[by_source]]]
    if method == 'source' or not len(ids):
        return ids
    left = p.left[p.source[ids]]
    if method == 'group':
        key = np.unique(left, return_inverse=True)[1]
        return ids[near_minimum(p.right[ids], key, unit)]
    # A previous row with no larger left and at least one whole
    # score unit smaller right strictly dominates, even after rounding.
    order = np.lexsort((p.right[ids], left))
    right = p.right[ids[order]]
    keep = right - np.minimum.accumulate(right) < unit
    return np.sort(ids[order[keep]])


def subset(p, ids):
    return Problem(p.spec, p.source[ids], p.right[ids], p.left, p.present)


def optimum(p):
    words, good = p.reference()
    live = np.flatnonzero(good)
    if not len(live):
        return None
    return int(live[words[live].argmin()])


@dataclass
class Column:
    """Precompute the current-reading index independently of the previous reading."""
    sources: np.ndarray
    local: np.ndarray
    right: np.ndarray
    by_source: np.ndarray

    @classmethod
    def build(cls, model, y, training_rows):
        e = model.edges[y]
        sources, inverse = np.unique(e.source, return_inverse=True)
        _, b = Spec().encode(np.empty(0), e.transition * e.emission, training_rows)
        local = inverse + 1
        return cls(sources, local, b, near_minimum(b, local, 1 << Spec().guard))

    def bind(self, costs, present):
        return Problem(Spec(), self.local, self.right, np.r_[0, costs[self.sources]],
                       np.r_[False, present[self.sources]])


def load_left(model, x, n, costs, present):
    """Refresh a reusable dense vector for one previous reading."""
    costs.fill(0)
    present.fill(False)
    if x in model.left:
        ids, left = model.left[x]
        costs[ids], _ = Spec().encode(left, np.empty(0), n)
        present[ids] = True


class FrontierIndex:
    """Reusable per-symbol tables, with no (previous,current) answer cache.

    One scratch vector is reused per instance. Use a separate instance per
    worker. For each y, sort by right word once and store a prefix length for
    every right word. At query time only a running minimum of left words is
    needed. Entries with an absent previous emission use a large sentinel.
    """
    missing = 1 << 60

    def __init__(self, model, n, currents=None):
        self.scratch = np.full(len(model.states), self.missing, np.int64)
        self.left = {x: (ids, Spec().encode(w, np.empty(0), n)[0])
                     for x,(ids,w) in model.left.items()}
        self.tables = {}
        for y in (model.edges if currents is None else currents):
            col = Column.build(model, y, n)
            original = col.by_source
            order = np.argsort(col.right[original], kind='stable')
            ids = original[order]
            right = col.right[ids]
            prefix = np.searchsorted(right, right - (1 << Spec().guard), side='right')
            sources = model.edges[y].source[ids]
            self.tables[y] = (ids, sources, right, prefix)

    @property
    def extra_bytes(self):
        return (self.scratch.nbytes + sum(w.nbytes for _, w in self.left.values())
                + sum(a.nbytes for t in self.tables.values() for a in t))

    def gather(self, x, sources):
        state, cost = self.left[x]
        self.scratch[state] = cost
        try:
            return self.scratch[sources]
        finally:
            self.scratch[state] = self.missing

    def _filter(self, x, y):
        _, sources, _, prefix = self.tables[y]
        left = self.gather(x, sources)
        best = np.empty(len(left)+1, np.int64)
        best[0] = self.missing
        np.minimum.accumulate(left, out=best[1:])
        return left, left < best[prefix]

    def candidates(self, x, y):
        if x not in self.left or y not in self.tables:
            return np.empty(0, np.int64)
        _, keep = self._filter(x, y)
        return np.sort(self.tables[y][0][keep])

    def problem(self, x, y):
        """Construct a packed scoring input without rebuilding the full edge list."""
        if x not in self.left or y not in self.tables:
            empty = np.empty(0, np.int64)
            return empty, Problem(Spec(), empty, empty, np.zeros(1,np.int64), np.zeros(1,bool))
        ids, _, right, _ = self.tables[y]
        left, keep = self._filter(x, y)
        selected = np.flatnonzero(keep)
        selected = selected[np.argsort(ids[selected])]
        live = left != self.missing
        left[~live] = 0
        p = Problem(Spec(), selected+1, right[selected], np.r_[0,left], np.r_[False,live])
        return ids[selected], p

    def scan(self, x, y):
        """Matched classical control. Scan the source index, skipping the frontier."""
        if x not in self.left or y not in self.tables:
            return None
        ids, sources, right, _ = self.tables[y]
        if not len(ids):
            return None
        words = (self.gather(x, sources) + right) >> Spec().guard
        best = words.min()
        if best >= self.missing >> Spec().guard:
            return None
        return int(ids[words == best].min())
