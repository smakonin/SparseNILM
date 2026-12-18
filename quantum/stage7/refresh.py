"""Count changing operands and exact fits through multi-reading updates."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from layouts import SEED, fit, make_layout, problem, save
from factors import path, minimum
from trellis import Decoder
from streams import CASES, stream
from synthetic import Balanced
from run import phase_stats, verify_score
from gates import execute
from verify import operands


def changes(a,old):
    if old is None:
        return len(a),sum(int(x).bit_count() for x in a)
    return int((a!=old).sum()),sum(int(x).bit_count() for x in a^old)


def real(case, starts=33):
    """An ideal unlimited cache retains the last vector per identical static row."""
    d = Decoder(case)
    obs = stream(case)
    stats = Counter()
    cache = {}
    largest = 0
    for i in np.linspace(0,len(obs)-8,starts,dtype=int):
        w = d.build(obs[i:i+8])
        if w is None:
            continue
        stats['supported'] += 1
        prev = w.initial
        src = w.start
        for layer in w.layers[:-1]:
            stats['groups'] += len(layer.count)
            largest = max(largest,int(layer.count.max()))
            a = prev[layer.src]
            for j in np.flatnonzero(layer.count>=4):
                begin,n = layer.first[j],int(layer.count[j])
                sl = slice(begin,begin+n)
                x,b = a[sl],layer.b[sl]
                key = (int(layer.dst[j]),src[layer.src[sl]].tobytes(),b.tobytes())
                old = cache.get(key)
                ca,cb = fit(x),fit(b)
                stats['eligible'] += 1
                stats['n4'] += int(n==4)
                stats['words'] += n
                stats['prefix'] += int(ca is not None)
                stats['link'] += int(cb is not None)
                stats['both'] += int(bool(ca and cb))
                stats['both_gt4'] += int(bool(ca and cb) and n>4)
                if old is not None:
                    stats['repeats'] += 1
                    stats['repeat_words'] += n
                    changed,flips = changes(x,old)
                    stats['changed_rows'] += int(changed>0)
                    stats['changed_words'] += changed
                    stats['bit_flips'] += flips
                    stats['shift_only'] += int(changed>0 and np.all(x-old==x[0]-old[0]))
                cache[key] = x.copy()
            prev = np.minimum.reduceat(a+layer.b,layer.first)
            src = layer.dst
    names = ('supported','groups','eligible','n4','words','prefix','link','both','both_gt4',
             'repeats','repeat_words','changed_rows','changed_words','bit_flips','shift_only')
    return dict(case=case,windows=starts,largest=largest,static_keys=len(cache),
                **{k:stats[k] for k in names})


def duration(fn,iterations):
    samples = []
    fn()
    for _ in range(5):
        start = perf_counter_ns()
        for __ in range(iterations):
            fn()
        samples.append((perf_counter_ns()-start)/(1000*iterations))
    return median(samples)


def refresh(label,n,records):
    """One fixed destination across seven transitions. Input words already available."""
    prev = old = None
    for step,y,a,b,ties,win in records:
        ca,cb = fit(a),fit(b)
        da,fa = changes(a,prev)
        db,fb = changes(b,old)
        p = problem(a,b)
        scan = lambda: int((a+b).argmin())
        if scan()!=win:
            raise ArithmeticError('Wrong predecessor')
        cpu = duration(scan,250)
        check = duration(lambda:(fit(a),fit(b)),10)
        fast = ''
        if ca and cb:
            if minimum(ca,cb)!=(int(a[win]+b[win]),win):
                raise ArithmeticError('Affine minimum disagrees')
            fast = duration(lambda:minimum(ca,cb),250)
        for layout in ('packed','bank4','structured','partials'):
            make = make_layout(layout)
            operands(p,verify_score(p,make)[0])
            c = make(p,0)
            np.testing.assert_array_equal(execute(c),p.better_mask(0))
            s = phase_stats(c)
            yield dict(sample=label,n=n,step=step,observation=y,layout=layout,
                       first_load=int(prev is None),prefix_words=da,link_words=db,
                       prefix_flips=fa,link_flips=fb,prefix_fit=int(bool(ca)),
                       link_fit=int(bool(cb)),winner=win,layer_ties=ties,
                       phase_cx=s['cx_equivalent'],read_cx=s['rom_cx_equivalent'],
                       qubits=c.n,scan_us=cpu,fit_us=check,bit_min_us=fast,
                       rebuild_us=duration(lambda:make(problem(a,b),0),1))
        prev,old = a,b


def balanced(n):
    model = Balanced(max(1024,n),n,1,SEED)
    for k in range(7):
        a,b = model.lists(k,0)
        yield k+1,model.obs[k+1],a,b,'',int((a+b).argmin())


def main(folder):
    folder.mkdir(parents=True,exist_ok=True)
    actual = []
    for case in sorted(CASES):
        r = real(case)
        actual.append(r)
        print(case,r['eligible'],r['both'],r['repeats'],flush=True)
    save(folder/'coverage.csv',actual)
    rows,audit = [],[]
    for n in (256,512,1024):
        rows.extend(refresh('balanced',n,balanced(n)))
        for mixed,label in ((False,'independent'),(True,'mixed')):
            records,states,cost = path(n,mixed)
            rows.extend(refresh(label,n,records))
            audit.append(dict(sample=label,n=n,states=' '.join(map(str,states)),score=cost,
                              reductions=n*7,tied=sum(r[-2] for r in records),
                              factor_checked=0 if mixed else n*7))
    save(folder/'refresh.csv',rows)
    save(folder/'paths.csv',audit)


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('output'))
    main(ap.parse_args().out)
