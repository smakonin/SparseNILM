"""Integer encodings for a two-reading SparseNILM phase oracle.

The current bin selects an edge ROM. The previous bin selects a source ROM.
The ROMs never contain complete path scores, winner IDs or threshold masks.
"""
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from qsv import SparseModel, padded_size

CASES = json.loads((ROOT / 'inputs/manifest.json').read_text())['cases']


def load(case):
    if case not in CASES:
        raise ValueError('Unknown SparseNILM case')
    return SparseModel(ROOT / 'inputs' / (case + '.json.gz')), CASES[case]['training_rows']


@dataclass(frozen=True)
class Spec:
    mode: str = 'log'
    frac: int = 16
    guard: int = 8

    def __post_init__(self):
        if self.mode not in ('log', 'product') or min(self.frac, self.guard) < 0:
            raise ValueError('Expected log or product mode and nonnegative bit counts')
        if self.mode == 'product' and self.guard:
            raise ValueError('Use zero guard bits for the product encoding')
        if self.frac + self.guard > 40:
            raise ValueError('Use at most 40 fractional and guard bits combined')

    @property
    def name(self):
        return f'{self.mode}_f{self.frac}_g{self.guard}'

    def encode(self, left, right, training_rows):
        """Return independently quantized words. Zero entries in left are invalid."""
        if self.mode == 'product':
            scaled = left * training_rows
            if not np.allclose(scaled, np.rint(scaled), atol=1.e-7, rtol=0):
                raise ValueError('Product mode needs empirical counts and the correct training length')
            a = np.rint(scaled).astype(np.int64)
            b = np.maximum(1, np.rint(right * (1 << self.frac))).astype(np.int64)
            if int(a.max(initial=0)) * int(b.max(initial=0)) >= (1 << 62):
                raise OverflowError('Product outside host simulation range')
        else:
            scale = 1 << (self.frac + self.guard)
            a = np.rint(-np.log2(np.where(left > 0, left, 1.)) * scale).astype(np.int64)
            # Add half a guard unit to one operand before summation. Discard
            # the guard bits once, after addition, for nearest rounding.
            bias = 1 << (self.guard - 1) if self.guard else 0
            b = np.rint(-np.log2(right) * scale).astype(np.int64) + bias
        return a, b

    def combine(self, a, b):
        if self.mode == 'product':
            return a * b
        return (a + b) >> self.guard


@dataclass
class Problem:
    spec: Spec
    source: np.ndarray       # edge -> local source, 0 reserved for padding
    right: np.ndarray        # edge -> quantized current factor
    left: np.ndarray         # local source -> quantized previous factor
    present: np.ndarray      # local source -> support flag

    def __post_init__(self):
        if (len(self.source) != len(self.right) or len(self.left) != len(self.present)
                or not len(self.present) or self.present[0] or self.left[0] != 0
                or np.any(self.source < 1) or np.any(self.source >= len(self.left))
                or np.any(self.right < 0) or np.any(self.left < 0)):
            raise ValueError('Invalid ROM contents')

    @property
    def size(self):
        return padded_size(len(self.source))

    @property
    def addr_bits(self):
        return self.size.bit_length() - 1

    @property
    def left_bits(self):
        return max(1, int(self.left.max(initial=0)).bit_length())

    @property
    def right_bits(self):
        return max(1, int(self.right.max(initial=0)).bit_length())

    @property
    def work_bits(self):
        if self.spec.mode == 'product':
            return self.left_bits + self.right_bits
        # Separate maxima suffice. No inspection of the winning edge.
        bound = int(self.left.max(initial=0)) + int(self.right.max(initial=0))
        return max(self.spec.guard + 1, bound.bit_length())

    @property
    def score_bits(self):
        return self.work_bits - self.spec.guard

    def at(self, i):
        """The measured incumbent is a classical input, including its score."""
        if not 0 <= i < self.size:
            raise IndexError(i)
        if i >= len(self.source):
            return 0, False
        s = self.source[i]
        return self.spec.combine(int(self.left[s]), int(self.right[i])), bool(self.present[s])

    def reference(self):
        """Host arithmetic for testing the gates only."""
        words = np.zeros(self.size, dtype=np.int64)
        valid = np.zeros(self.size, dtype=bool)
        words[:len(self.source)] = self.spec.combine(self.left[self.source], self.right)
        valid[:len(self.source)] = self.present[self.source]
        return words, valid

    def better_mask(self, old):
        words, valid = self.reference()
        threshold, supported = self.at(old)
        if not supported:
            return valid
        better = (words < threshold if self.spec.mode == 'log' else words > threshold)
        return valid & (better | ((words == threshold) & (np.arange(self.size) < old)))


def prepare(model, training_rows, previous, current, spec=Spec()):
    """Use a local address per distinct source of the current observation."""
    edges = model.edges.get(current)
    if edges is None:
        empty = np.empty(0, np.int64)
        return Problem(spec, empty, empty, np.zeros(1, np.int64), np.zeros(1, bool))
    sources, inverse = np.unique(edges.source, return_inverse=True)
    full = np.zeros(len(model.states))
    if previous in model.left:
        ids, weights = model.left[previous]
        full[ids] = weights
    left = np.r_[0., full[sources]]
    a, b = spec.encode(left, edges.transition * edges.emission, training_rows)
    return Problem(spec, inverse + 1, b, a, left > 0)
