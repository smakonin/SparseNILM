"""Construct the frozen eligible lists for offline finite-budget analysis.

The temporary numeric files are native endianness and are never required
to run the quantum search. Generate them locally from the archived evidence.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import gzip
import hashlib
import json

import numpy as np

from ambiguity9 import read
from matched4 import POLICIES
from controller import Bank
from forward9 import rows_for
from oracle9 import ladder_cx, candidates, compress, cap, CASES
from qsv import SparseModel
from trials9 import read_case, arrays

WIDTHS = tuple(sorted({f for lev, _ in POLICIES.values() for f in lev}))
COHORTS = {'r1hz': (269,3534), 'ampds52': (1372,6360), 'blocks': (2530,13103),
           'reserved': (1673,5695), 'original': (16318,102981)}
# Columns in each file are in true key order. The n+1st column is padding.
# Planes: n, frequency, address-zero rank, changed destination, M_f and CX_f.
STATIC = 4
PLANES = STATIC + 2 * len(WIDTHS)

def streams(evidence, group):
    if group == 'original':
        for name in sorted(CASES):
            model,pairs,_,_ = read_case(name)
            yield name,model,pairs,candidates
        return
    home = group in ('ampds52','r1hz')
    root = evidence/'households'/group if home else (evidence/'reserved' if group=='reserved' else evidence)
    for r in read(root/'forward_manifest.csv'):
        if home and int(r['loads'])==19:
            continue
        path = root/r['file']
        test = root/('test'+r['block']+'.npy')
        if (hashlib.sha256(gzip.decompress(path.read_bytes())).hexdigest()!=r['model_sha256']
                or hashlib.sha256(test.read_bytes()).hexdigest()!=r['test_sha256']):
            raise ValueError('Changed model or test data')
        model = SparseModel(path)
        obs = np.load(test,allow_pickle=False)[:,0].tolist()
        pairs = [(x,y,num) for (x,y),num in Counter(zip(obs,obs[1:])).items()]
        yield group+'_'+r['block']+'_'+r['loads'],model,pairs,rows_for

def encode_batch(rows,d):
    """Collect mark counts, costs and error indicators for one padded size."""
    a,b,n = arrays([(x,y) for x,y,_,_ in rows],d)
    bank = Bank(a,b,n,21,WIDTHS)
    order = np.argsort(np.where(np.arange(d)<n[:,None],a+b,1<<60),kind='stable',axis=1)
    result = np.zeros((len(n),PLANES,d+1),dtype=np.int32)
    result[:,0,0] = n
    result[:,1,0] = [r[-1] for r in rows]
    result[:,2,0] = np.argmin(order,axis=1)
    idx = np.arange(len(n))[:,None]
    for i,(_,_,dst,_) in enumerate(rows):
        dst = np.asarray(dst)
        result[i,3,:n[i]] = dst[order[i,:n[i]]]!=dst[order[i,0]]
        result[i,3,n[i]] = dst[0]!=dst[order[i,0]]
    for j,f in enumerate(WIDTHS):
        plane = STATIC+2*j
        result[:,plane,:d] = bank.levels[f].count[idx,order]
        result[:,plane+1,:d] = bank.price(f,idx,order)+ladder_cx(bank.q)
        if (np.any(result[:,plane+1,:d]<=0) or np.any(result[:,plane,:d]<np.minimum(np.arange(d),n[:,None]))
                or np.any(result[:,plane,:d]>=n[:,None]+(np.arange(d)>=n[:,None]))):
            raise ArithmeticError('Invalid marked count or price')
    return result

def batches(evidence,group):
    for name,model,pairs,extract in streams(evidence,group):
        by_d=defaultdict(list)
        for x,y,num in pairs:
            row=extract(model,x,y)
            if row is None or not len(row[0]): continue
            n=len(row[0])
            if n<=cap(n,20)+1:continue
            d=1<<(n-1).bit_length()
            by_d[d].append((compress(row[0],21),compress(row[1],21),row[2],int(num)))
        for d,records in sorted(by_d.items()):
            for k in range(0,len(records),64):
                yield name,d,encode_batch(records[k:k+64],d)

def prepare(evidence,group,out):
    out.mkdir(parents=True,exist_ok=True)
    paths={}
    totals=defaultdict(Counter)
    try:
        for name,d,data in batches(evidence,group):
            if d not in paths:
                paths[d]=(out/f'{group}-{d}.bin').open('wb')
            data.tofile(paths[d])
            totals[d]['lists']+=len(data)
            totals[d]['calls']+=int(data[:,1,0].sum())
            totals[d]['live']+=int(data[:,0,0].sum())
            totals[d]['min_n']=min(totals[d].get('min_n',d),int(data[:,0,0].min()))
            totals[d]['max_n']=max(totals[d]['max_n'],int(data[:,0,0].max()))
    finally:
        for h in paths.values():h.close()
    actual=tuple(sum(x[k] for x in totals.values()) for k in ('lists','calls'))
    if actual!=COHORTS[group]:
        raise ArithmeticError((group,actual,COHORTS[group]))
    (out/(group+'.json')).write_text(json.dumps(totals,indent=2,sort_keys=True)+'\n')
    print(group,actual,'distinct and occurrence-weighted lists',dict(totals),flush=True)

def load_group(root,group,d):
    a=np.memmap(root/f'{group}-{d}.bin',dtype=np.int32,mode='r').reshape(-1,PLANES,d+1)
    if len(a)!=json.loads((root/(group+'.json')).read_text())[str(d)]['lists']:
        raise ArithmeticError('Input length')
    return a

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--evidence',type=Path,default=Path('evidence'))
    ap.add_argument('--out',type=Path,default=Path('output/large/inputs'))
    ap.add_argument('--groups',choices=COHORTS,nargs='+',default=list(COHORTS))
    args=ap.parse_args()
    for group in args.groups:prepare(args.evidence,group,args.out)
