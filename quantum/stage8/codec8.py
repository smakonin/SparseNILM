"""Round each Stage 7 operand independently, without fitting to labels."""
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'stage7'))
from layouts import make_layout, problem, save
from trellis import Decoder, BITS, quantize
from streams import CASES, INPUT, INFO, digest, stream
from encoding import Spec

INITIAL = (*range(17),20,BITS)
PRECISIONS = tuple(range(BITS+1))


def compress(a,f):
    if not 0<=f<=BITS:
        raise ValueError('Invalid fractional precision')
    d = BITS-f
    return a if not d else (a+(1<<(d-1)))>>d


def encoded(a,b,f):
    p = problem(a,b)
    p.spec = Spec('log',f,0)
    return p


def candidates(model,x,y):
    """Original edge order restricted to positive support. No score-based pruning."""
    e = model.edges[y]
    ids,left = model.left[x]
    src = np.zeros(len(model.states))
    src[ids] = left
    values = src[e.source]
    keep = values>0
    a = quantize(-np.log2(values[keep]))
    b = quantize(-np.log2(e.transition[keep]*e.emission[keep]))
    floating = values[keep]*e.transition[keep]*e.emission[keep]
    return a,b,e.destination[keep],floating


def refine(a,b,coarse):
    """The entire exact top set lies within one coarse unit of the minimum."""
    ids = np.flatnonzero(coarse<=coarse.min()+1)
    return int(ids[(a[ids]+b[ids]).argmin()]),len(ids)
