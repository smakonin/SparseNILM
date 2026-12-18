"""Evaluate three forward blocks or the separate shorter reserved fit."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import json
from pathlib import Path
import sys
import shutil

import numpy as np

from oracle9 import HERE, PRIMARY, compress, save
from codec8 import INFO,digest,quantize
from qsv import SparseModel,read_model
from trials9 import arrays,account
from controller import Bank,simulate
from truth import LABELS,decode,measures

SCHEDULES = {'fixed21':(21,), 'fixed12':(12,), 'adaptive2':(2,*PRIMARY,21),
             'adaptive4':(*PRIMARY,21),'hold2':(2,21),'hold4':(4,21),
             'hold8':(8,21),'hold12':(12,21),'hold2reset':(2,21),'jump2':(2,21)}
SCHEDULES.update({f'hold{f}':(f,21) for f in (3,5,6,7)})
LOADS = (2,5,10,15,19)
SEEDS = (20261221,20261222)


def train(out,reserved=False):
    sys.path.insert(0,str(HERE.parents[1]))
    from libPMF import EmpiricalPMF
    from libSSHMM import SuperStateHMM,frange
    source = HERE.parents[1]/'datasets/AMPdsR1_1min_A.csv'
    if digest(source.read_bytes())!=INFO['original_sha256'][source.name]:
        raise ValueError('Changed recording')
    with source.open() as h:
        reader = csv.reader(h)
        header = next(reader)
        cols = [header.index(k) for k in ['WHE',*LABELS[:-1]]]
        days = np.array([[int(float(r[k])*10) for k in cols] for r in reader],np.int64)
    data = np.column_stack([days,days[:,0]-days[:,1:].sum(axis=1)])
    if data.min()<0:
        raise ValueError('Check residuals')
    manifest = []
    for block in ((3,) if reserved else range(3)):
        begin = block*91*1440
        stop = begin+(77 if reserved else 84)*1440
        past = data[begin:stop]
        test = data[stop-1:stop+7*1440]
        np.save(out/f'test{block}.npy',test,allow_pickle=False)
        pmfs = []
        for m,label in enumerate(LABELS):
            pmf = EmpiricalPMF(label,2000,past[:,1+m].tolist(),verbose=False)
            pmf.quantize(4,0.00021,verbose=False)
            pmfs.append(pmf)
            n = m+1
            if n not in LOADS:
                continue
            model = SuperStateHMM(pmfs,list(frange(0,200.1,.1)),verbose=False)
            model.build_batch(past[:,0].tolist(),past[:,1:1+n],verbose=False)
            raw = json.dumps([model],default=lambda obj:obj._asdict(),sort_keys=True,
                             separators=(',',':')).encode()
            name = f'model{block}_{n:02}.json.gz'
            (out/name).write_bytes(gzip.compress(raw,mtime=0))
            manifest.append(dict(block=block,loads=n,file=name,train_start=begin,
                train_end_exclusive=stop,test_start=stop,test_end_exclusive=stop+10080,
                model_sha256=digest(raw),test_sha256=digest((out/f'test{block}.npy').read_bytes())))
        print('Trained block',block,flush=True)
    save(out/'forward_manifest.csv',manifest)


def rows_for(model,x,y):
    if x not in model.left or y not in model.edges:
        return None
    e,v = model.score(x,y)
    ok = v>0
    if not ok.any():
        return None
    ids,left = model.left[x]
    arr = np.zeros(len(model.states))
    arr[ids] = left
    a = quantize(-np.log2(arr[e.source[ok]]))
    b = quantize(-np.log2(e.transition[ok]*e.emission[ok]))
    return a,b,e.destination[ok],v[ok]


def evaluate(task, *, trace=None, count_addresses=False, misses=None):
    out,meta = task
    block,n = int(meta['block']),int(meta['loads'])
    path = out/meta['file']
    test = out/f'test{block}.npy'
    if (digest(gzip.decompress(path.read_bytes()))!=meta['model_sha256'] or
            digest(test.read_bytes())!=meta['test_sha256']):
        raise ValueError('Input hash mismatch')
    data = np.load(test,allow_pickle=False)
    m,raw = SparseModel(path),read_model(path)
    truth = data[1:,1:n+1]
    hidden = np.column_stack([np.take(col,v,mode='clip')
                              for col,v in zip(raw['bin_obs'],truth.T,strict=True)])
    occurrences = defaultdict(list)
    for i,key in enumerate(zip(data[:-1,0],data[1:,0])):
        occurrences[key].append(i)
    ref = np.zeros(len(truth),np.int64)
    groups = defaultdict(list)
    absent = singleton = 0
    for (x,y),at in occurrences.items():
        result = rows_for(m,int(x),int(y))
        if result is None:
            absent += len(at)
            continue
        a,b,dst,v = result
        ref[at] = dst[v.argmax()]
        if len(a)==1:
            singleton += len(at)
            continue
        groups[1<<(len(a)-1).bit_length()].append((a,b,dst,at))
    base = decode(ref,m.radices)
    metrics = [dict(block=block,loads=n,seed=0,policy='float',**r)
               for r in measures(raw,truth,hidden,ref,base)]
    summary,guards = [],[]
    for seed in SEEDS:
        stats = {name:Counter() for name in SCHEDULES}
        results = {name:ref.copy() for name in SCHEDULES}
        rescue = {k:ref.copy() for k in ('adaptive2','adaptive4')}
        extra = Counter()
        for d,items in sorted(groups.items()):
            for start in range(0,len(items),512):
                chunk = items[start:start+512]
                a,b,sizes = arrays([(r[0],r[1]) for r in chunk],d)
                dst = np.zeros_like(a)
                for i,item in enumerate(chunk):
                    dst[i,:len(item[2])] = item[2]
                where = np.concatenate([r[3] for r in chunk])
                rows = np.repeat(np.arange(len(chunk)),[len(r[3]) for r in chunk])
                for target in (21,12):
                    levels = (*range(2,9),12) if target==21 else ()
                    bank = Bank(compress(a,target),compress(b,target),sizes,target,levels)
                    best = bank.levels[target].order[rows,0]
                    for name,schedule in SCHEDULES.items():
                        if schedule[-1]!=target:
                            continue
                        res = simulate(bank,schedule,rows,[seed,block,n,d,start],20,
                                       escalate=not name.startswith('hold'),
                                       restart_on_conflict=not name.startswith('hold') or name=='hold2reset')
                        account(res,stats[name],bank,schedule,rows)
                        picked = dst[rows,res['chosen']]
                        results[name][where] = picked
                        if count_addresses:
                            stats[name]['address_misses'] += int((res['chosen']!=best).sum())
                        if misses is not None:
                            for pos in np.flatnonzero(res['chosen']!=best):
                                r=int(rows[pos])
                                i=int(where[pos])
                                x,y=map(int,data[i:i+2,0])
                                _,p=m.score(x,y)
                                p=p[p>0]
                                ideal,actual=int(best[pos]),int(res['chosen'][pos])
                                scores=bank.full[r,:sizes[r]]
                                misses.append(dict(block=block,loads=n,seed=seed,policy=name,
                                    minute=i,previous=x,current=y,live=int(sizes[r]),bits=target,
                                    best=ideal,chosen=actual,tied_best=int((scores==scores[ideal]).sum()),
                                    gap=int(scores[actual]-scores[ideal]),
                                    best_dst=int(dst[r,ideal]),chosen_dst=int(dst[r,actual]),
                                    float_gap_ulps=float((p.max()-p[actual])/np.spacing(p.max()))))
                        if trace is not None and name in ('fixed21','adaptive2','hold7'):
                            # Read-only per-minute accounting for chronological omissions.
                            key = (int(seed),name)
                            if key not in trace:
                                trace[key] = np.zeros((len(truth),7),np.int64)
                            trace[key][where] = np.column_stack((
                                res['cx'],res['fine_reads'],res['chosen']!=best,
                                dst[rows,best]!=picked,ref[where]!=picked,
                                dst[rows,best]!=ref[where],res['switched']))
                        if name in rescue:
                            rescue[name][where] = picked
                            for loc in np.flatnonzero(res['final_precision']==21):
                                i = where[loc]
                                edges,scores = m.score(int(data[i,0]),int(data[i+1,0]))
                                rescue[name][i] = edges.destination[scores.argmax()]
                                extra[name,'rows'] += 1
                                extra[name,'live'] += int(sizes[rows[loc]])
                                extra[name,'raw'] += len(scores)
                        stats[name]['encoding'] += int((dst[rows,best]!=ref[where]).sum())
                        stats[name]['search'] += int((dst[rows,best]!=picked).sum())
        for name,c in stats.items():
            info = dict(block=block,loads=n,seed=seed,policy=name)
            values = results[name]
            summary.append(dict(**info,pairs=len(truth),unsupported=absent,singletons=singleton,
                                joint_changes=int((values!=ref).sum()),**c))
            metrics.extend(dict(**info,**r) for r in measures(raw,truth,hidden,values,base))
        for name,ids in rescue.items():
            guards.append(dict(block=block,loads=n,seed=seed,policy=name,
                               rescans=extra[name,'rows'],live=extra[name,'live'],raw=extra[name,'raw'],
                               changes=int((ids!=ref).sum()),cx=stats[name]['cx']))
    print(block,n,'checked',flush=True)
    return summary,metrics,guards


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('output'))
    ap.add_argument('--jobs',type=int,default=1)
    source = ap.add_mutually_exclusive_group()
    source.add_argument('--train',action='store_true')
    source.add_argument('--inputs',type=Path,help='Copy frozen inputs from a companion evidence directory')
    ap.add_argument('--reserved',action='store_true',help='Separate shorter training block')
    args = ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if (args.train or args.inputs) and (args.out/'forward_manifest.csv').exists():
        with (args.out/'forward_manifest.csv').open() as h:
            if {int(r['block']) for r in csv.DictReader(h)}!=({3} if args.reserved else {0,1,2}):
                raise ValueError('Use a separate output folder for the reserved interval')
    if args.train:
        train(args.out,args.reserved)
    if args.inputs:
        manifest = args.inputs/'forward_manifest.csv'
        with manifest.open() as h:
            blocks = {int(r['block']) for r in csv.DictReader(h)}
        if blocks!=({3} if args.reserved else {0,1,2}):
            raise ValueError('Expected the selected forward blocks in --inputs')
        for b in blocks:
            for name in [f'test{b}.npy',*[f'model{b}_{n:02}.json.gz' for n in LOADS]]:
                shutil.copyfile(args.inputs/name,args.out/name)
        shutil.copyfile(manifest,args.out/manifest.name)
    with (args.out/'forward_manifest.csv').open() as h:
        tasks = [(args.out,row) for row in csv.DictReader(h)]
    if {int(r['block']) for _,r in tasks}!=({3} if args.reserved else {0,1,2}):
        raise ValueError('Use a separate output folder for the reserved interval')
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        runs = list(pool.map(evaluate,tasks))
    for name,rows in zip(('forward','forward_loads','guard'),zip(*runs),strict=True):
        save(args.out/(name+'.csv'),[r for group in rows for r in group])
