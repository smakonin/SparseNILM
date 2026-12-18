"""Crossover conditions and binomial uncertainty for Stage 5 rank search."""
from pathlib import Path
import sys
import math

import numpy as np

STAGE5 = Path(__file__).resolve().parents[1]/'stage5'
sys.path.insert(0, str(STAGE5))
from trellis import padded_size
from simulate import draws
from experiment import SEED, save

FACTORS = (4,8,12,16,24,32)
PRIMARY = 16


def cap(n, factor=PRIMARY):
    if n < 1 or factor < 1:
        raise ValueError('Use positive group size and factor')
    return math.ceil(factor*math.sqrt(padded_size(n)))


def use_search(n, factor=PRIMARY):
    return cap(n,factor)+1 < n


def intervals(factor, last=1<<20):
    """Contiguous integer ranges admitted by the strict switch within 1..last."""
    result = []
    d = 1
    while d//2 < last:
        lo = max(d//2+1, cap(d,factor)+2)
        hi = min(d,last)
        if lo <= hi:
            if result and result[-1][1]+1==lo:
                result[-1] = (result[-1][0],hi)
            else:
                result.append((lo,hi))
        d *= 2
    return result


def upper(k,n,alpha=0.05):
    """One-sided exact binomial upper confidence limit, via tail inversion."""
    if not (0 <= k <= n and n>0 and 0<alpha<1):
        raise ValueError('Invalid binomial inputs')
    if k==0:
        return -math.expm1(math.log(alpha)/n)
    if k==n:
        return 1.
    lo,hi = k/n,1.
    log_c = math.lgamma(n+1)-math.lgamma(k+1)-math.lgamma(n-k+1)
    for _ in range(48):
        p = (lo+hi)/2
        mass = math.exp(log_c + k*math.log(p) + (n-k)*math.log1p(-p))
        cdf = mass
        for j in range(k,0,-1):
            mass *= (j/(n-j+1))*((1-p)/p)
            cdf += mass
            if mass < 1e-16 or cdf>alpha:
                break
        if cdf>alpha:
            lo = p
        else:
            hi = p
    return hi
