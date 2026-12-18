"""Optional local check on exact classical controls, with prepared lists.

Times exclude table preparation, matching readings to list numbers and any
cache lookup. Cached work evaluates each distinct list once in first-use
order. Timings are specific to the host. They do not price a quantum query.
"""
import argparse
from collections import defaultdict
import ctypes as ct
import json
import os
from pathlib import Path
import platform
import random
from statistics import median
import subprocess
import tempfile
from time import perf_counter_ns

import numpy as np

from large_inputs9 import COHORTS,streams
from oracle9 import stream,compress
from query_target9 import write_rows

NAMES=('sum_two_words','online_screen','stored_bound','stored_sum')
SEQUENCE=((0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1))
SEED=170921
FLAGS=['-O3','-std=c++17','-fPIC','-shared']


def compiler(tmp):
    path=Path(tmp)/'classical_screen.so'
    src=Path(__file__).resolve().with_name('classical_screen.cpp')
    cxx=os.environ.get('CXX','c++')
    subprocess.run([cxx,*FLAGS,str(src),'-o',str(path)],check=True)
    ver=subprocess.check_output([cxx,'--version'],text=True).splitlines()[0]
    run=ct.CDLL(str(path)).score_lists
    run.argtypes=[ct.c_int]+[ct.c_void_p]*6+[ct.c_uint32,ct.c_void_p]
    run.restype=ct.c_int
    return run,ver


def prepare(rows,sequence):
    seq=np.ascontiguousarray(sequence,dtype=np.uint32)
    if len(rows)>=1<<32 or len(seq)>=1<<32 or (len(seq) and seq.max()>=len(rows)):
        raise ValueError('Bad list index or number of calls')
    offsets=np.cumsum([0]+[len(a) for a,b in rows],dtype=np.uint64)
    if np.any(np.diff(offsets)>=1<<32) or any(len(a)!=len(b) for a,b in rows):
        raise ValueError('Invalid list length')
    a,b=[np.concatenate(x).astype(np.int64,copy=False) for x in zip(*rows,strict=True)]
    sums=a+b
    bounds=(a>>19)+(b>>19)
    if len(a) and (a.min()<0 or b.min()<0 or a.max()>=1<<32 or b.max()>=1<<32 or
                   sums.max()>=1<<32 or bounds.max()>=1<<16):
        raise ArithmeticError('Word overflow')
    addresses=np.asarray([int((x+y).argmin()) if len(x) else (1<<32)-1 for x,y in rows],dtype=np.uint32)
    arrays=(a.astype(np.uint32),b.astype(np.uint32),bounds.astype(np.uint16),sums.astype(np.uint32),offsets)
    return arrays,seq,addresses


def run_one(run,arrays,order,winners,blocks,rng):
    out=np.empty(len(order),np.uint32)
    want=winners[order]
    ptrs=[v.ctypes.data for v in (*arrays,order)]+[len(order),out.ctypes.data]
    records=[]
    for block in range(-1,blocks):
        schedule=list(SEQUENCE)
        rng.shuffle(schedule)
        for i,seq in enumerate(schedule):
            for pos,method in enumerate(seq):
                # Invalidate any previous output before each timed call.
                np.bitwise_not(want,out=out)
                start=perf_counter_ns()
                code=run(method,*ptrs)
                elapsed=perf_counter_ns()-start
                if code!=0 or not np.array_equal(want,out):
                    raise ArithmeticError('Changed the first winning address')
                if block>=0:
                    records.append(dict(trial=block*4+i+1,position=pos+1,
                                        method=NAMES[method],ns=elapsed))
    return records


def values(evidence,g,name):
    if g=='original':return stream(name)
    folder=evidence/'households'/g if g in ('r1hz','ampds52') else (
        evidence/'reserved' if g=='reserved' else evidence)
    return np.load(folder/('test'+name.split('_')[1]+'.npy'),allow_pickle=False)[:,0].tolist()


def tables(rows):
    by=defaultdict(list)
    for r in rows:by[r['group'],r['basis'],r['case'],r['method']].append(int(r['ns']))
    summaries=[]
    for g in dict.fromkeys(r['group'] for r in rows):
        for basis in ['fresh','cached']:
            cases=sorted({r['case'] for r in rows if r['group']==g})
            medians={m:sum(median(by[g,basis,k,m]) for k in cases) for m in NAMES}
            for m in NAMES:
                summaries.append(dict(group=g,basis=basis,method=m,models=len(cases),
                    trials_per_model=len(by[g,basis,cases[0],m]),ms=medians[m]*1e-6,
                    ratio=medians[m]/medians[NAMES[0]]))
    return summaries


def benchmark(evidence,out,groups,blocks):
    rng=random.Random(SEED)
    logs=[]
    with tempfile.TemporaryDirectory() as tmp:
        run,ver=compiler(tmp)
        meta=dict(system=platform.system(),os_version=platform.mac_ver()[0] or platform.release(),
                  architecture=platform.machine(),compiler=ver,flags=FLAGS,seed=SEED,
                  python=platform.python_version(),numpy=np.__version__,blocks=blocks)
        (out/'classical_platform.json').write_text(json.dumps(meta,indent=2)+'\n')
        for g in groups:
            for name,model,pairs,extract in streams(evidence,g):
                symbols=values(evidence,g,name)
                index={(x,y):i for i,(x,y,_) in enumerate(pairs)}
                order=[index[x,y] for x,y in zip(symbols,symbols[1:])]
                if not np.array_equal(np.bincount(order),[w for x,y,w in pairs]):
                    raise ArithmeticError('Input order does not match the frequencies')
                rows=[]
                for x,y,_ in pairs:
                    row=extract(model,x,y)
                    rows.append((np.empty(0,np.int64),)*2 if row is None else
                                (compress(row[0],21),compress(row[1],21)))
                arrays,seq,winners=prepare(rows,order)
                del rows
                distinct=np.asarray(list(dict.fromkeys(order)),dtype=np.uint32)
                for k,ids in [('fresh',seq),('cached',distinct)]:
                    records=run_one(run,arrays,ids,winners,blocks,rng)
                    for r in records:
                        logs.append(dict(group=g,case=name,basis=k,calls=len(ids),**r))
                print(g,name,len(order),len(distinct),flush=True)
                del arrays
            write_rows(out/'classical_trials.csv',logs)
            write_rows(out/'classical_summary.csv',tables(logs))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evidence',type=Path,default=Path('evidence'))
    p.add_argument('--out',type=Path,default=Path('output/query_target'))
    p.add_argument('--groups',choices=COHORTS,nargs='+',default=list(COHORTS))
    p.add_argument('--blocks',type=int,default=4)
    a=p.parse_args()
    if a.blocks<1:p.error('Require at least one block of four repetitions')
    a.out.mkdir(exist_ok=True,parents=True)
    benchmark(a.evidence,a.out,a.groups,a.blocks)
