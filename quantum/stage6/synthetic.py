"""Balanced hidden Markov models with controllable local predecessor counts."""
from pathlib import Path
import argparse
import csv
import itertools

import numpy as np

from boundary import PRIMARY, cap, padded_size, save, use_search
from trellis import quantize

OBS = (0,3,13,11,6,1,7,12)
STATES = (256,512,1024,2048,4096,8192,16384)
DIVISORS = (16,8,4,2,1)
# Explicit tests include power-of-two discontinuities and matched local widths.
SCENARIOS = sorted(set(
    [(1024,k,1) for k in (60,120,192,251,252,256,257,352,364,365,384,512,513,514,768,1024)]
    + [(1024,1024,b) for b in DIVISORS]
    + [(s,s//2,b) for s,b in ((256,1),(512,1),(2048,2),(2048,4),(4096,4),(4096,8))]
    + [(512,512,1),(2048,2048,2)]))


class Balanced:
    """K outgoing/incoming arcs. Each observed predecessor block contributes K/B."""
    stride = 37

    def __init__(self, size, degree, bins, seed):
        if (size<2 or size & (size-1) or not 1<=degree<=size or bins<1
                or size%bins or degree%bins):
            raise ValueError('Use power-of-two size and a bin count dividing size and degree')
        self.size,self.degree,self.bins = size,degree,bins
        self.live = degree//bins
        self.m = size//bins
        self.obs = tuple(x%bins for x in OBS)
        rng = np.random.default_rng([seed,6,size,degree])
        initial = rng.exponential(size=size)
        self.prior = initial/initial.sum()
        self.initial = quantize(-np.log2(self.prior[self.obs[0]::bins]))
        # The weights and graph for a given size and degree do not depend on bins.
        self.transition = rng.exponential(size=(size,degree))
        self.transition /= self.transition.sum(axis=1,keepdims=True)
        self.cache = {}

    def layer(self, step):
        x,y = self.obs[step:step+2]
        key = x,y
        if key not in self.cache:
            start = ((y-x)*pow(self.stride,-1,self.bins))%self.bins if self.bins>1 else 0
            offsets = np.arange(start,self.degree,self.bins)
            dst = np.arange(y,self.size,self.bins)[:,None]
            source = (dst-self.stride*offsets)%self.size
            b = quantize(-np.log2(self.transition[source,offsets]))
            self.cache[key] = ((source//self.bins).astype(np.int32),b)
        return self.cache[key]

    def lists(self, step, dest):
        prefix = self.initial
        for i in range(step):
            src,b = self.layer(i)
            prefix = (prefix[src]+b).min(axis=1)
        src,b = self.layer(step)
        return prefix[src[dest]],b[dest]


def grid(folder):
    with (folder/'sweep.csv').open() as f:
        samples = {int(r['n']):r for r in csv.DictReader(f) if int(r['factor'])==PRIMARY}
    rows = []
    for size,divisor,bins in itertools.product(STATES,DIVISORS,DIVISORS):
        k = size//divisor
        m,n = size//bins,k//bins
        use = use_search(n)
        q = float(samples[n]['queries']) if n>1 else 1.
        # Six intermediate reductions per live state. The seventh step stays classical.
        rows.append(dict(states=size,degree=k,density=k/size,bins=bins,ambiguity=1/bins,
                         compatible_states=m,live=n,padded=padded_size(n),cap=cap(n),
                         switch=int(use),interior_mean=q,interior_ratio=q/n,
                         path_ratio=(1+6*(q/n if use else 1))/7,
                         classical_edges=7*m*n))
    return rows


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('output'))
    folder = ap.parse_args().out
    rows = grid(folder)
    save(folder/'grid.csv',rows)
    print(len(rows),'structural combinations,',sum(r['switch'] for r in rows),'switched')
