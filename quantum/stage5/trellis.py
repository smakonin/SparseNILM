"""Sparse, windowed Viterbi decoding with forward and backward reachability."""
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

from streams import CASES, INPUT, digest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'stage4'))
from access import Problem, Spec, compiler, reduce_ids, subset
from qsv import SparseModel, model_bytes, padded_size

BITS = 24
SCALE = 1 << BITS
SPEC = Spec('log', BITS, 0)


def quantize(log_cost):
    return np.rint(log_cost*SCALE).astype(np.int64)


@dataclass
class Layer:
    src: np.ndarray           # index in previous layer's state list
    dst: np.ndarray           # compact state IDs, one per reachable destination
    first: np.ndarray         # start offset of each destination's incoming edges
    count: np.ndarray
    b: np.ndarray             # edge costs, 24 fractional bits
    log_b: np.ndarray
    edge: np.ndarray          # original edge address in the current symbol's column

    def keep(self, needed, previous_size):
        """Restrict to paths that reach the end. Preserve original tie order."""
        live = np.repeat(needed, self.count)
        parent = self.src[live]
        prev = np.zeros(previous_size, bool)
        prev[parent] = True
        remap = np.cumsum(prev)-1
        counts = self.count[needed]
        reduced = Layer(remap[parent], self.dst[needed], np.cumsum(counts)-counts, counts,
                        self.b[live], self.log_b[live], self.edge[live])
        return reduced, prev


@dataclass
class Window:
    start: np.ndarray
    initial: np.ndarray
    log_initial: np.ndarray
    layers: list
    inspected: int
    forward_edges: int

    @property
    def work(self):
        return sum(len(layer.src) for layer in self.layers)

    def states(self, model, choices):
        return [int(model.states[self.start[choices[0]]])] + [
            int(model.states[layer.dst[j]]) for layer,j in zip(self.layers,choices[1:],strict=True)]


class Decoder:
    def __init__(self, case):
        path = INPUT/(case+'.json.gz')
        if digest(model_bytes(path)) != CASES[case]['model_sha256']:
            raise ValueError('Changed model')
        self.case = case
        self.model = SparseModel(path)
        m = self.model
        self.index = np.full(len(m.states), -1, np.int32)
        compact = {s:k for k,s in enumerate(m.states)}
        self.initial = {}
        for x,(states,prob) in m.left.items():
            log = -np.log2(prob)
            self.initial[x] = states, quantize(log), log
        self.columns = {}
        for y,e in m.edges.items():
            log = -np.log2(e.transition * e.emission)
            dest = np.fromiter((compact[j] for j in e.destination), np.int32, len(e))
            self.columns[y] = e.source, dest, quantize(log), log

    def build(self, observations, trim=True):
        """Independent windows use the fitted prior at their first observation."""
        if len(observations) < 2:
            raise ValueError('Use at least two readings')
        if observations[0] not in self.initial:
            return None
        start, a, log_a = self.initial[observations[0]]
        current, layers = start, []
        inspected = active = 0
        for y in observations[1:]:
            if y not in self.columns:
                return None
            source, dest, b, log_b = self.columns[y]
            self.index[current] = np.arange(len(current))
            src = self.index[source]
            self.index[current] = -1
            ids = np.flatnonzero(src >= 0)
            if not len(ids):
                return None
            d = dest[ids]
            first = np.r_[0, np.flatnonzero(d[1:] != d[:-1])+1]
            current = d[first]
            counts = np.diff(np.r_[first,len(ids)])
            layers.append(Layer(src[ids],current,first,counts,b[ids],log_b[ids],ids))
            inspected += len(source)
            active += len(ids)
        if trim and len(layers)>1:
            need = np.ones(len(current),bool)
            for t in range(len(layers)-1,-1,-1):
                previous_size = len(layers[t-1].dst) if t else len(start)
                layers[t],need = layers[t].keep(need,previous_size)
            start, a, log_a = start[need], a[need], log_a[need]
        return Window(start, a, log_a, layers, inspected, active)


def winners(values, layer):
    """Stable minimum in each consecutive group, including exact ties."""
    low = np.minimum.reduceat(values, layer.first)
    where = np.where(values == np.repeat(low,layer.count), np.arange(len(values)), len(values))
    return np.minimum.reduceat(where, layer.first)


def trace(window, parents, last):
    choices = [int(last)]
    for back in reversed(parents):
        choices.append(int(back[choices[-1]]))
    return choices[::-1]


def exact(window, floating=False):
    """Return all state indices, total cost, and scores before the final transition."""
    score = window.log_initial if floating else window.initial
    back = []
    for layer in window.layers:
        previous = score
        values = previous[layer.src] + (layer.log_b if floating else layer.b)
        win = winners(values,layer)
        back.append(layer.src[win])
        score = values[win]
    last = int(score.argmin())
    return trace(window,back,last), score[last].item(), previous


def path_count(window):
    """Count legal paths in float64. Large counts are approximate."""
    n = np.ones(len(window.start))
    for layer in window.layers:
        n = np.add.reduceat(n[layer.src], layer.first)
    total = float(n.sum())
    if not np.isfinite(total):
        raise OverflowError('Path count exceeds the census range')
    return total


def problem(a,b):
    """Stage 4 packed circuit with two separate words per candidate."""
    n = len(a)
    if n != len(b):
        raise ValueError('Mismatched factor sizes')
    return Problem(SPEC, np.arange(1,n+1), b, np.r_[0,a], np.arange(n+1)>0)


def final_candidates(window, prefix):
    last = window.layers[-1]
    p = problem(prefix[last.src],last.b)
    return reduce_ids(p,'frontier')
