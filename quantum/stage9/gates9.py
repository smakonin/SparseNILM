"""Drive the adaptive controller with actual phases and state-vector diffusion."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from oracle9 import (CASES, PRIMARY, SEED, candidates, compress, make_phase, export,
                     predicate, save, statevector, validate)
from controller import Bank,simulate
from encoding import load

SCHEDULE = (*PRIMARY,21)


class GateBank(Bank):
    def __init__(self,a,b,schedule):
        d = 1<<(len(a)-1).bit_length()
        super().__init__(np.pad(a,(0,d-len(a)))[None,:],np.pad(b,(0,d-len(b)))[None,:],
                         [len(a)],schedule[-1],schedule)
        self.factors = a,b
        self.cache = {}
        self.log = []

    def sample(self,f,row,old,steps,u,v):
        if len(row)!=1:
            raise ValueError('One explicit trajectory at a time')
        o,j = int(old[0]),int(steps[0])
        if j:
            key = f,o
            if key not in self.cache:
                mask,s,c = validate(*self.factors,self.target,f,o)
                if (s['cx_equivalent']!=self.price(f,0,o)
                    or s['rom_cx_equivalent']!=self.levels[f].read[0]
                    or int(mask.sum())!=self.levels[f].count[0,o]):
                    raise ArithmeticError('Gate and sampling models disagree')
                self.cache[key] = mask,s['cx_equivalent']
            mask,cx = self.cache[key]
            probabilities = statevector(mask,j)**2
            draw = int(np.searchsorted(np.cumsum(probabilities),v[0]*probabilities.sum()))
        else:
            draw,cx = int(v[0]*self.d),0
        self.log.append(dict(round=len(self.log)+1,bits=f,old=o,steps=j,draw=draw,
                             phase_cx=cx*j))
        return np.array([draw],np.int32)


def run(out,qasm):
    out.mkdir(parents=True,exist_ok=True)
    examples = [(k,58,60) for k in sorted(CASES)]
    examples += [('paper_15',133,147),('paper_19',138,138),('paper_10',94,94)]
    results,trace = [],[]
    for i,(case,x,y) in enumerate(examples):
        a,b,dst,v = candidates(load(case)[0],x,y)
        a,b = compress(a,21),compress(b,21)
        bank = GateBank(a,b,SCHEDULE)
        result = simulate(bank,SCHEDULE,[0],[SEED,92,i])
        item = {k:int(vals[0]) for k,vals in result.items()}
        if item['cx']!=sum(r['phase_cx'] for r in bank.log)+item['diffusion_cx']:
            raise ArithmeticError('Uncharged phase')
        best = int((a+b).argmin())
        header = dict(case=case,x=x,y=y)
        results.append(dict(**header,n=len(a),best=best,hit=int(item['chosen']==best),
                            destination=dst[item['chosen']],original=dst[v.argmax()],
                            thresholds=len(bank.cache),**item))
        trace.extend(dict(**header,**r) for r in bank.log)
        print(case,x,y,item['raises'],item['cx'],flush=True)
        if qasm and case=='paper_02':
            for f in SCHEDULE:
                mask,stats,c = validate(a,b,21,f,1)
                stem = f'{case}_{x}_{y}_f{f}'
                export(c,out/stem)
                (out/(stem+'_input.json')).write_text(json.dumps(dict(
                     target=21,f=f,prefix=a.tolist(),link=b.tolist(),incumbent=1,
                     marked=np.flatnonzero(mask).tolist()),indent=2)+'\n')
    save(out/'gates.csv',results)
    save(out/'rounds.csv',trace)


def aer(out):
    from aer_check import check_problem,qiskit,qiskit_aer
    checks = []
    for case,old in [('paper_02',1),('week_02',0)]:
        a,b,_,_ = candidates(load(case)[0],58,60)
        a,b = compress(a,21),compress(b,21)
        for f in SCHEDULE:
            p,c = make_phase(a,b,21,f,old)
            # Aer must check the distinct-challenger predicate, not plain <.
            context = SimpleNamespace(spec=p.spec,addr_bits=p.addr_bits,
                better_mask=lambda i:predicate(a,b,21,f,i))
            result = check_problem(context,old,lambda *_:c,case,58,60,out,'_adaptive')
            checks.append(result)
    (out/'aer.json').write_text(json.dumps(dict(qiskit=qiskit.__version__,
                         aer=qiskit_aer.__version__,cases=checks),indent=2)+'\n')


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('output'))
    ap.add_argument('--qasm',action='store_true')
    args = ap.parse_args()
    run(args.out,args.qasm)
    if args.qasm:
        aer(args.out)
