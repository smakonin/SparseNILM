"""Train R1Hz and duration-matched AMPds controls with the original SparseNILM code."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from forward9 import INFO, HERE, LABELS, digest, save
from r1hz_minutes import ORDER, TRAIN, TEST, COUNTS, SOURCE_SHA

sys.path.insert(0,str(HERE.parents[1]))
from libPMF import EmpiricalPMF
from libSSHMM import SuperStateHMM,frange

# End of each original forward training interval. The last is the reserved fit.
STOPS = (120960,252000,383040,504000)
MEAN_HASH = '9694c8286b626bc20eab6f80f26e45aaaadb8a8bd17ce4841496a467074475ae'


def load_amp(source):
    if digest(source.read_bytes())!=INFO['original_sha256']['AMPdsR1_1min_A.csv']:
        raise ValueError('AMPds R1 checksum mismatch')
    with source.open(newline='') as f:
        table=csv.reader(f)
        header=next(table)
        cols=[header.index(k) for k in ('WHE',*LABELS[:-1])]
        v=np.array([[int(float(r[j])*10) for j in cols] for r in table],np.int64)
    return np.column_stack([v,v[:,0]-v[:,1:].sum(axis=1)])


def fit(block,observations,labels,stop,loads,out):
    """The future rows are cut off before forming any histogram."""
    start=stop-TRAIN
    past=observations[start:stop]
    test=observations[stop-1:stop+TEST]
    if past.shape!=(TRAIN,1+len(labels)) or test.shape!=(TEST+1,1+len(labels)):
        raise ValueError('Chronological split')
    if past.min()<0 or past.max()>=2000 or test.min()<0 or test.max()>=2000:
        raise ValueError('Unsupported current')
    testpath=out/f'test{block}.npy'
    np.save(testpath,test,allow_pickle=False)
    sha=digest(testpath.read_bytes())
    manifest=[]
    pmfs=[]
    for n,label in enumerate(labels,1):
        pmf=EmpiricalPMF(label,2000,past[:,n].tolist(),verbose=False)
        pmf.quantize(4,0.00021,verbose=False)
        pmfs.append(pmf)
        if n not in loads:
            continue
        model=SuperStateHMM(pmfs,list(frange(0,200.1,.1)),verbose=False)
        model.build_batch(past[:,0].tolist(),past[:,1:1+n],verbose=False)
        raw=json.dumps([model],default=lambda obj:obj._asdict(),sort_keys=True,
                       separators=(',',':')).encode()
        filename=f'model{block}_{n:02}.json.gz'
        (out/filename).write_bytes(gzip.compress(raw,mtime=0))
        manifest.append(dict(block=block,loads=n,file=filename,train_start=start,
                             train_end_exclusive=stop,test_start=stop,test_end_exclusive=stop+TEST,
                             model_sha256=digest(raw),test_sha256=sha))
    print('Fitted',block,[r['loads'] for r in manifest],flush=True)
    return manifest


def train(args):
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    if args.r1hz:
        meta=json.loads((args.r1hz/'provenance.json').read_text())
        v=np.load(args.r1hz/'r1hz.npy',allow_pickle=False)
        if meta['source_sha256']!=SOURCE_SHA or digest(v.tobytes())!=MEAN_HASH:
            raise ValueError('Independent minute audit mismatch')
        results=fit(4,v,ORDER,TRAIN,COUNTS,out)
        (out/'provenance.json').write_text(json.dumps(meta,indent=2)+'\n')
    else:
        v=load_amp(args.ampds)
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            tasks=[pool.submit(fit,i,v[start-TRAIN:start+TEST],LABELS,TRAIN,
                               (*COUNTS,19),out) for i,start in enumerate(STOPS)]
            results=[]
            for start,task in zip(STOPS,tasks,strict=True):
                for row in task.result():
                    for name in ('train_start','train_end_exclusive','test_start','test_end_exclusive'):
                        row[name]+=start-TRAIN
                    results.append(row)
    save(out/'forward_manifest.csv',results)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--r1hz',type=Path,help='Directory containing minute arrays and provenance')
    group.add_argument('--ampds',type=Path,help='AMPdsR1_1min_A.csv')
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--jobs',type=int,default=1)
    train(parser.parse_args())
