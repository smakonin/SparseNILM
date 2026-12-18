"""Run paired fixed and adaptive searches on every pair occurrence."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

from oracle9 import (CASES, PRIMARY, SEED, candidates, compress, save, stream)
from controller import Bank, simulate
from boundary import cap
from experiment import read_case
from truth import features, measures, decode

PAIR = {'fixed21':(21,), 'fixed12':(12,), 'adaptive4':(*PRIMARY,21),
        'direct4':(4,21), 'adaptive2':(2,*PRIMARY,21), 'adaptive8':(8,12,21),
        'direct12':(12,21)}
FIELDS = ('phases','checks','fine_reads','fallback','raises','switched',
          'target_phases','cx','read_cx','target_cx','diffusion_cx')


def account(result,totals,bank,schedule,rows):
    for name in FIELDS:
        totals[name] += int(result[name].sum())
    totals['runs'] += len(rows)
    totals['reached_target'] += int((result['final_precision']==schedule[-1]).sum())
    totals['target_used'] += int((result['target_phases']>0).sum())
    totals['queries'] += int((result['phases']+result['checks']).sum())
    # Count widths of actual phase calls separately from the capacity that
    # must be provisioned if every configured level can be called.
    for f in schedule:
        used = result[f'phases_{f}']
        widths = bank.levels[f].widths[rows]*3+2*bank.q+1
        totals['capacity'] = max(totals['capacity'],int(widths.max()))
        totals['peak'] = max(totals['peak'],int(widths[used>0].max(initial=0)))
        totals['qubit_phases'] += int((used*widths).sum())
        totals['bit_phases'] += int(used.sum())*f


def arrays(data,d):
    n = np.array([len(x) for x,y in data])
    a = np.zeros((len(n),d),np.int64)
    b = np.zeros_like(a)
    for i,(x,y) in enumerate(data):
        a[i,:len(x)],b[i,:len(y)] = x,y
    return a,b,n


ROBUST = {'fixed21':(21,), 'plus_fixed21':(21,), 'plus_fixed12':(12,),
          'adaptive4':(*PRIMARY,21), 'plus4':(*PRIMARY,21),
          'plus2':(2,*PRIMARY,21)}


def evaluate(task):
    case,rep,robust = task
    caseid = sorted(CASES).index(case)
    model,pairs,refs,_ = read_case(case)
    data = stream(case)
    occurrences = defaultdict(list)
    for i,key in enumerate(zip(data,data[1:])):
        occurrences[key].append(i)
    base = np.zeros(len(data)-1,np.int64)
    groups = defaultdict(list)
    unsupported = singleton = 0
    for (x,y,freq),ref in zip(pairs,refs,strict=True):
        where = np.array(occurrences[x,y])
        if len(where)!=freq:
            raise ArithmeticError('Pair ordering')
        a,b,dst,original = candidates(model,x,y)
        if not len(a):
            unsupported += freq
            continue
        if dst[original.argmax()]!=ref['k']:
            raise ArithmeticError('Broken original reference')
        base[where] = ref['k']
        if len(a)==1:
            singleton += freq
            continue
        groups[1<<(len(a)-1).bit_length()].append((a,b,dst,where))
    policies = PAIR if rep==0 else {k:PAIR[k] for k in ('fixed21','adaptive4')}
    if robust:
        policies = ROBUST
    output = {name:base.copy() for name in policies}
    totals = {name:Counter() for name in policies}
    hist = Counter()
    misses = []
    hybrid = {k:Counter({i:0 for i in (*FIELDS,'runs','capacity','peak','qubit_phases',
              'bit_phases','queries','reached_target','target_used','cpu_words','cpu_groups')})
              for k in policies if policies[k][-1]==21}
    selected = {k:np.full(len(base),-1,np.int64) for k in hybrid}
    for d,items in sorted(groups.items()):
        block = max(8,524288//d)
        for start in range(0,len(items),block):
            chunk = items[start:start+block]
            a,b,n = arrays([(r[0],r[1]) for r in chunk],d)
            dst = np.zeros_like(a)
            for i,(_,_,ids,_) in enumerate(chunk):
                dst[i,:len(ids)] = ids
            at = np.concatenate([item[3] for item in chunk])
            rows = np.repeat(np.arange(len(chunk)),[len(item[3]) for item in chunk])
            for target in sorted(set(seq[-1] for seq in policies.values())):
                methods = {k:v for k,v in policies.items() if v[-1]==target}
                levels = set().union(*methods.values())
                bank = Bank(compress(a,target),compress(b,target),n,target,levels)
                optimum = bank.levels[target].order[rows,0]
                for name,schedule in methods.items():
                    res = simulate(bank,schedule,rows,[SEED+rep,9,caseid,d,start],
                                   factor=20 if name.startswith('plus') else 16)
                    track = totals[name]
                    chosen = res['chosen']
                    output[name][at] = dst[rows,chosen]
                    track['address_misses'] += int((chosen!=optimum).sum())
                    track['search_changes'] += int((dst[rows,chosen]!=dst[rows,optimum]).sum())
                    track['encoding_changes'] += int((dst[rows,optimum]!=base[at]).sum())
                    account(res,track,bank,schedule,rows)
                    for pos in np.flatnonzero(chosen!=optimum):
                        z = at[pos]
                        misses.append(dict(case=case,seed=SEED+rep,policy=name,index=z,
                            x=data[z],y=data[z+1],n=n[rows[pos]],width=d,addr=chosen[pos],
                            reference_addr=optimum[pos],joint_change=int(dst[rows[pos],chosen[pos]]!=base[z]),
                            final_bits=res['final_precision'][pos],raises=res['raises'][pos],
                            checks=res['checks'][pos],phases=res['phases'][pos]))
                    if name in hybrid:
                        take = n[rows]>cap(d,20 if robust else 16)+1
                        if take.any():
                            account({k:v[take] for k,v in res.items()},hybrid[name],bank,schedule,rows[take])
                        hybrid[name]['cpu_words'] += int(n[rows[~take]].sum())
                        hybrid[name]['cpu_groups'] += int((~take).sum())
                        selected[name][at] = dst[rows,np.where(take,chosen,optimum)]

                    for f in schedule:
                        hist[name,f,'phases'] += int(res[f'phases_{f}'].sum())
                        hist[name,f,'ends'] += int((res['final_precision']==f).sum())
    raw,truth,hidden = features(case)
    refstates = decode(base,raw['Km'])
    summary,loads,stages = [],[],[]
    for name,schedule in policies.items():
        values = output[name]
        for r in measures(raw,truth,hidden,values,refstates):
            loads.append(dict(case=case,seed=SEED+rep,policy=name,**r))
        summary.append(dict(case=case,seed=SEED+rep,policy=name,pairs=len(base),
                            unsupported=unsupported,singletons=singleton,
                            joint_changes=int((values!=base).sum()),**totals[name]))
        for f in schedule:
            stages.append(dict(case=case,seed=SEED+rep,policy=name,bits=f,
                               phases=hist[name,f,'phases'],ends=hist[name,f,'ends']))
    switches,hloads = [],[]
    for name,track in hybrid.items():
        ids = selected[name]
        if int((ids<0).sum())!=unsupported+singleton:
            raise ArithmeticError('Missing prediction')
        ids[ids<0] = base[ids<0]
        switches.append(dict(case=case,policy=name,seed=SEED+rep,pairs=len(base),
                             unsupported=unsupported,singletons=singleton,
                             joint_changes=int((ids!=base).sum()),**track))
        for r in measures(raw,truth,hidden,ids,refstates):
            hloads.append(dict(case=case,seed=SEED+rep,policy=name,**r))
    print(case,rep,'adaptive saving',round(1-totals['adaptive4']['cx']/totals['fixed21']['cx'],4),
          'changes',int((output['adaptive4']!=base).sum()),flush=True)
    return summary,loads,stages,misses,switches,hloads


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('output'))
    ap.add_argument('--jobs',type=int,default=1)
    ap.add_argument('--robust',action='store_true')
    args = ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    tasks = [(case,rep,args.robust) for rep in range(4 if args.robust else 2)
             for case in sorted(CASES)]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(evaluate,tasks))
    for name,rows in zip(('pairs','loads','levels','misses','hybrid','hybrid_loads'),zip(*results),strict=True):
        prefix = 'robust_' if args.robust else ''
        save(args.out/(prefix+name+'.csv'),[r for group in rows for r in group])
