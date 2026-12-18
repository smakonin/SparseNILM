"""Recount original windows and stress emission support on frozen AMPds graphs."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from boundary import FACTORS, STAGE5, save, use_search
from streams import CASES, stream
from trellis import Decoder
from qsv import entries, read_model
from census import study


def graph(case, model):
    raw = read_model(STAGE5.parent/'inputs'/(case+'.json.gz'))
    compact = {s:k for k,s in enumerate(model.states)}
    incoming = {compact[j]:np.array([compact[i] for i,p in entries(col) if p>0],np.int32)
                for item in raw['A']['vectors'] if item for j,col in [item]}
    degree = np.array([len(incoming.get(k,())) for k in range(len(compact))])
    if degree.sum()!=model.transitions:
        raise ArithmeticError('Transition support changed')
    return incoming,degree


def merged(decoder, incoming, width):
    """Only support is used. A merged nonnegative emission is live iff any member is."""
    states = {}
    for x,(ids,weights) in decoder.model.left.items():
        states.setdefault(x//width, set()).update(ids[weights>0])
    result = object.__new__(Decoder)
    result.index = np.full(len(decoder.model.states),-1,np.int32)
    result.initial, result.columns = {}, {}
    for symbol,support in states.items():
        indices = np.array(sorted(support),np.int32)
        dummy = np.zeros(len(indices),np.int8)
        result.initial[symbol] = indices,dummy,dummy
        rows = [incoming.get(i,()) for i in indices]
        src = np.concatenate(rows).astype(np.int32)
        dst = np.repeat(indices, [len(a) for a in rows])
        dummy = np.zeros(len(src),np.int8)
        result.columns[symbol] = src,dst,dummy,dummy
    return result


def analyze(task):
    case,folder = task
    # Repeat all Stage 5 window lengths to recover the individual fan-in histograms.
    study(case,folder)
    decoder = Decoder(case)
    incoming,degree = graph(case,decoder.model)
    data = stream(case)
    starts = np.linspace(0,len(data)-8,33,dtype=int)
    rows = []
    for width in [1,4,16,64,256,max(decoder.model.left)+1]:
        d = merged(decoder,incoming,width)
        samples = Counter(tuple(x//width for x in data[i:i+8]) for i in starts)
        hist = np.zeros(int(degree.max())+1,np.int64)
        terminal = []
        for obs,f in samples.items():
            w = d.build(obs)
            if width==1:
                orig = decoder.build(obs)
                if (orig is None)!=(w is None) or (orig is not None and w.work!=orig.work):
                    raise ArithmeticError('Original graph mismatch')
            if w is None:
                continue
            for layer in w.layers[:-1]:
                hist += f*np.bincount(layer.count,minlength=len(hist))
            terminal.extend([len(w.layers[-1].src)]*f)
        group = np.flatnonzero(hist)
        row = dict(case=case,model_states=len(degree),transitions=int(degree.sum()),
                   density=float(degree.sum()/len(degree)**2),raw_max=int(degree.max()),
                   bin_tenths=width,symbols=len(d.initial),windows=len(starts),
                   supported=len(terminal),groups=int(hist.sum()),peak=int(group.max(initial=0)),
                   mean=float(hist@np.arange(len(hist))/hist.sum()),
                   terminal_mean=float(np.mean(terminal)))
        for c in FACTORS:
            row[f'switch_{c}'] = sum(int(hist[n]) for n in group if use_search(n,c))
        rows.append(row)
    return rows


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--jobs',type=int,default=1)
    ap.add_argument('--out',type=Path,default=Path('output'))
    args = ap.parse_args()
    folder = args.out/'real'
    folder.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        tasks = [pool.submit(analyze,(c,folder)) for c in reversed(CASES)]
        rows = [row for x in reversed(tasks) for row in x.result()]
    save(args.out/'real.csv',rows)
