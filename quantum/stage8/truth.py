"""Aligned submeter readings, mixed-radix decoding and disaggregation metrics."""
import csv
import gzip
import json
import numpy as np

from codec8 import CASES, HERE, INPUT, INFO, digest, stream
from qsv import read_model

LABELS = CASES['paper_19']['labels']


def prepare():
    """Rebuild the evaluation slice from the repository's AMPds Release 1 CSV."""
    path = HERE.parents[1]/'datasets/AMPdsR1_1min_A.csv'
    if digest(path.read_bytes())!=INFO['original_sha256'][path.name]:
        raise ValueError('Recording changed')
    with path.open() as f:
        rows = csv.reader(f)
        header = next(rows)
        cols = [header.index(k) for k in ['WHE',*LABELS[:-1]]]
        bounds = {'paper':(1,52001),'week':(514464,524544)}
        blocks = {k:[] for k in bounds}
        for i,row in enumerate(rows):
            if 1<=i<52001 or i>=514464:
                values = [int(float(row[j])*10) for j in cols]
                residual = values[0]-sum(values[1:])
                if min(values)<0 or residual<0:
                    raise ValueError('Review original negative-reading handling')
                blocks['paper' if i<52001 else 'week'].append(values+[residual])
        if i!=524543:
            raise ValueError('Unexpected row count')
    checks = {}
    for scope,block in blocks.items():
        if [r[0] for r in block]!=list(stream(scope+'_19')[1:]):
            raise ValueError('Truth is misaligned')
        raw = (','.join(['WHE',*LABELS])+'\n'+''.join(
            ','.join(map(str,r))+'\n' for r in block)).encode()
        (HERE/(scope+'.csv.gz')).write_bytes(gzip.compress(raw,mtime=0))
        checks[scope] = digest(raw)
    (HERE/'truth.json').write_text(json.dumps(checks,indent=2)+'\n')


def load_truth(case):
    scope = case.split('_')[0]
    raw = gzip.decompress((HERE/(scope+'.csv.gz')).read_bytes())
    if digest(raw)!=json.loads((HERE/'truth.json').read_text())[scope]:
        raise ValueError('Submeter data changed')
    data = np.loadtxt(raw.splitlines()[1:],delimiter=',',dtype=np.int64)
    np.testing.assert_array_equal(data[:,0],stream(case)[1:])
    np.testing.assert_array_equal(data[:,0],data[:,1:].sum(axis=1))
    labels = CASES[case]['labels']
    if labels!=LABELS[:len(labels)]:
        raise ValueError('Unexpected load order')
    return data[:,1:1+len(labels)]


def decode(ids,radices):
    """Same order as SuperStateHMM.detangle_k."""
    work = np.asarray(ids,np.int64)
    result = np.empty((len(ids),len(radices)),np.int64)
    for j in reversed(range(len(radices))):
        work,result[:,j] = np.divmod(work,radices[j])
    if np.any(work):
        raise ValueError('Invalid super-state')
    return result


def features(case):
    model = read_model(INPUT/(case+'.json.gz'))
    truth = load_truth(case)
    hidden = np.column_stack([np.take(col,v,mode='clip')
                              for col,v in zip(model['bin_obs'],truth.T,strict=True)])
    return model,truth,hidden


def measures(model,truth,hidden,ids,base):
    """Use unrounded ratios. Give pooled and per-load results in the original order."""
    states = decode(ids,model['Km'])
    estimate = np.column_stack([np.take(col,v) for col,v in
                                zip(model['bin_peaks'],states.T,strict=True)])
    tp = ((states>0)&(hidden>0)).sum(axis=0)
    on = (states>0).sum(axis=0)+(hidden>0).sum(axis=0)
    penalty = np.where((states>0)&(hidden>0),abs(states-hidden),0).sum(axis=0)/model['Km']
    delta = abs(estimate-truth)
    numerators = [tp,on,penalty,delta.sum(axis=0),truth.sum(axis=0),
                  (states!=base).sum(axis=0),(states==hidden).sum(axis=0)]
    for j,label in enumerate(['all',*model['labels']]):
        t,n,p,d,total,changed,correct = [v[j-1] if j else v.sum() for v in numerators]
        count = len(ids)*(1 if j else len(model['labels']))
        yield dict(load=label,predictions=count,changed=int(changed),
                   state_accuracy=correct/count,f1=2*t/n if n else 0.,
                   fs_f1=2*(t-p)/n if n else 0.,
                   disagg=1-d/(2*total) if total else '',
                   mae_A=d/(10*count),absolute_error_dA=int(d),actual_dA=int(total))


if __name__=='__main__':
    prepare()
