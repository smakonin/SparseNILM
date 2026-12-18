"""Optional independent scoring check with the parent SparseNILM libraries."""
import argparse
from pathlib import Path
import sys

from codec8 import CASES, HERE, INPUT, save, stream
from experiment import read_case, records
from qsv import read_model
from truth import load_truth


def verify(folder):
    sys.path.insert(0,str(HERE.parents[1]))
    from libSSHMM import SuperStateHMM
    from libAccuracy import Accuracy

    table = {(r['case'],r['load']):r for r in records(folder/'appliances.csv') if r['f']=='float'}
    rows = []
    for case in sorted(CASES):
        _,pairs,ref,_ = read_case(case)
        winners = {(x,y):r['k'] for (x,y,_),r in zip(pairs,ref,strict=True)}
        m = SuperStateHMM()
        m._fromdict(read_model(INPUT/(case+'.json.gz')))
        acc = Accuracy(m.M,1)
        data = stream(case)
        for x,y,truth in zip(data[:-1],data[1:],load_truth(case).tolist(),strict=True):
            states = m.detangle_k(winners[x,y])
            acc.classification_result(0,states,m.obs_to_bins(truth),m.Km)
            acc.measurement_result(0,m.y_estimate(states,breakdown=True),truth)
        for k,label in enumerate(['all',*m.labels]):
            row = table[case,label]
            i = k-1
            if (acc.diff(i)!=int(row['absolute_error_dA']) or acc.truth(i)!=int(row['actual_dA'])):
                raise ArithmeticError((case,label,'Measurement total changed'))
            # The original rounds precision and recall before taking the harmonic mean.
            values = dict(f1=acc.fscore(i),fs_f1=acc.fs_fscore(i),disagg=acc.kolter(i))
            for metric,value in values.items():
                if row[metric] and abs(float(row[metric])-value)>0.00016:
                    raise ArithmeticError((case,label,metric,row[metric],value))
            rows.append(dict(case=case,load=label,**values,absolute_error_dA=acc.diff(i),
                             actual_dA=acc.truth(i)))
    save(folder/'original_metrics.csv',rows)
    print(len(rows),'original metric rows verified')


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('output'))
    verify(ap.parse_args().out)
