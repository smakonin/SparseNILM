"""Audit shot-paired feedback outputs and the two compiled decision tables locally."""
import argparse,csv,json,math,hashlib
from pathlib import Path
import numpy as np
from feedback9 import example,plan,prediction,decision,SHOTS

def verify(ok,message):
    if not ok:raise ArithmeticError(message)

def wilson(hits,n):
    if not n:return None,None,None
    z=1.959963984540054
    p=hits/n
    mid=(hits+.5*z*z)/(n+z*z)
    half=z*math.sqrt(n*p*(1-p)+z*z/4)/(n+z*z)
    return p,max(0.,mid-half),min(1.,mid+half)

def groups(inst,h):
    j,k=h&3,h>>2
    names=['all']
    if j==inst.win:names+=['first_win']
    elif j==inst.loss:
        names+=['first_conflict','both' if k==inst.win else 'conflict_no_win']
    else:names+=['first_neutral']
    return names

def analysis(matrices):
    matrices=np.asarray(matrices)
    verify(matrices.shape==(8,16,16) and matrices.dtype.kind in 'iu' and matrices.min()>=0,'Invalid counts')
    verify(np.all(matrices.sum(axis=(1,2))==SHOTS),'Missing shots')
    summary=[];detail=[]
    for slot,(idx,arm) in enumerate(plan()):
        inst=example(idx)
        totals={}
        for h,row in enumerate(matrices[slot]):
            i,f,k,t=decision(inst,arm,h)
            tag,p=prediction(inst,arm,h)
            verify(t==tag,'Incorrect flags')
            total=int(row.sum())
            data=row.reshape(4,4)
            correct=int(data[tag,:].sum())
            win=int(data[:,inst.win].sum())
            joint=int(data[tag,inst.win])
            for group in groups(inst,h):
                z=totals.setdefault(group,np.zeros(6))
                z+=np.array([total,correct,win,joint,p[inst.win],1])
            detail.append(dict(slot=slot,case=inst.case,arm=arm,history=h,first=h%4,second=h//4,
                               incumbent=i,precision=f,controller_power=k,ideal_tag=tag,
                               ideal_p_winner=p[inst.win],shots=total,tag_correct=correct,
                               third_winner=win,joint=joint))
        verify(totals['all'][0]==SHOTS and
               np.allclose(totals['all'],totals['first_win']+totals['first_neutral']+totals['first_conflict'])
               and np.allclose(totals['first_conflict'],totals['both']+totals['conflict_no_win']),'Partition mismatch')
        for g,z in totals.items():
            n=int(z[0])
            r=dict(slot=slot,case=inst.case,arm=arm,scope=g,n=n,ideal_p_winner=z[4]/z[5])
            for key,value in zip(('correct','win','joint'),z[1:4]):
                r[key]=int(value)
                est,lo,hi=wilson(int(value),n)
                r[key+'_rate'],r[key+'_lo'],r[key+'_hi']=est,lo,hi
            summary.append(r)
    return summary,detail

def write(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

def report(folder,circuits=False):
    run=json.loads((folder/'run.json').read_text())
    verify(run['order']==[list(p) for p in plan()],'Unexpected order')
    for name,value in run['files'].items():
        verify(hashlib.sha256((folder/name).read_bytes()).hexdigest()==value,name)
    counts=json.loads((folder/'joint.json').read_text())
    summary,detail=analysis(counts)
    for path,rows in [('summary.csv',summary),('histories.csv',detail)]:
        with (folder/path).open(newline='') as f:
            observed=list(csv.DictReader(f))
        verify(len(rows)==len(observed),'Row count')
        for old,new in zip(observed,rows):
            for k,v in new.items():
                if isinstance(v,float):
                    verify(math.isclose(v,float(old[k]),abs_tol=1e-12),k)
                else:verify(str(v)==old[k],k)
    if circuits:
        from qiskit import qpy
        from feedback_compact import check_ideal,trial
        with (folder/'circuits.qpy').open('rb') as f:programs=qpy.load(f)
        verify(len(programs)==8,'Circuit count')
        for slot,(i,a) in enumerate(plan()):
            check_ideal(trial(i,a),i,a)
            audit=check_ideal(programs[slot],i,a)
            verify(audit==run['checks'][slot],f'Circuit {slot}')
        print('Replayed 128 ideal branches before and after routing.')
    for r in summary:
        if r['scope'] in ('all','conflict_no_win','first_win'):
            print(r['case'],r['arm'],r['scope'],r['n'],r['correct'],r['win'],r['joint'])
    print('Verified 16,384 shots, 128 histories and all 48 outcome summaries.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'pilot'/'feedback')
    parser.add_argument('--circuits',action='store_true')
    opts=parser.parse_args()
    report(opts.out,opts.circuits)
