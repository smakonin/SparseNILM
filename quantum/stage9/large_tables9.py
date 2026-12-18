"""Summarize the two predeclared error limits and the exploratory budget sensitivities.

Shared global budget factors are applied to each cohort. There is no
per-list budget selection. The position of a candidate in a padded list
is fixed by the source, not by this diagnostic.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np

from large_law9 import FIELDS,DEFAULT_ROOT
from large_inputs9 import load_group,POLICIES,COHORTS

def save(path,rows):
    with path.open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def first_pass(x,limit):
    good=(x[0]<=limit[0])&(x[1]<=limit[1])
    return int(good.argmax()) if good.any() else None

def factor_index(cents,d):
    """ceil(cents * sqrt(d)/100)-1 without floating-point rounding."""
    return math.isqrt(cents*cents*d-1)//100

def get_cohort(inputs,cohort,coarse,dense):
    sizes=sorted(map(int,json.loads((inputs/(cohort+'.json')).read_text())))
    hist={}
    calls=distinct=0
    integer={key:np.zeros((len(FIELDS),80)) for key in POLICIES}
    fine={key:np.zeros((len(FIELDS),7901)) for key in POLICIES} if dense else None
    for d in sizes:
        inputs_d=load_group(inputs,cohort,d)
        n,w=inputs_d[:,0,0],inputs_d[:,1,0]
        if np.any(n<=math.ceil(20*math.sqrt(d))+1):
            raise ArithmeticError('List outside frozen eligibility mask')
        hist[d]=np.bincount(n,weights=w,minlength=d+1).astype(np.int64)
        calls+=int(w.sum())
        distinct+=len(n)
        mapping=[factor_index(j,d) for j in range(100,8001)]
        if any(mapping[(k-1)*100]+1!=math.ceil(k*math.sqrt(d)) for k in range(1,81)):
            raise ArithmeticError('Budget mapping')
        for key in POLICIES:
            with (coarse/cohort/f'{d}-{key}.csv').open(newline='') as h:rows=list(csv.DictReader(h))
            if (len(rows)!=80 or any((r['policy'],int(r['factor']),int(r['d']),int(r['calls']),int(r['budget']))!=
                    (key,k,d,int(w.sum()),math.ceil(k*math.sqrt(d))) for k,r in enumerate(rows,1))):
                raise ArithmeticError((cohort,key,d))
            integer[key]+=np.array([[float(r[f]) for r in rows] for f in FIELDS])
            if dense:
                detail=np.load(dense/cohort/f'{d}-{key}.npy',allow_pickle=False)
                if detail.shape!=(len(FIELDS),math.ceil(80*math.sqrt(d))):
                    raise ArithmeticError('Short sensitivity output')
                fine[key]+=detail[:,mapping]
    if (distinct,calls)!=COHORTS[cohort]:raise ArithmeticError('Cohort size changed')
    return hist,calls,integer,fine

def eligibility(hist,cents):
    incoming=0
    scan=0
    frozen=0
    rechecked=0
    for d,bins in hist.items():
        n=np.arange(d+1)
        charge=factor_index(cents,d)+2
        incoming+=int(bins[charge+1:].sum())
        scan+=int(n@bins)
        frozen+=int(bins.sum())*charge
        rechecked+=int(np.minimum(n,charge)@bins)
    return dict(still_eligible=incoming,scan=scan,allowance=frozen,rechecked=rechecked)

def grid_results(hist,calls,work,ref,scale):
    top=work['fixed21'][:,scale*(ref-1)]
    rows=[]
    for key,arr in work.items():
        pos=first_pass(arr,top)
        ok=pos is not None
        j=pos if ok else arr.shape[1]-1
        if not np.isfinite(arr).all():raise ArithmeticError('Nonfinite expected work')
        # Up to the comparison point, a longer budget cannot erase already paid work.
        if (np.diff(arr[4,:j+1])<-1.e-9*arr[4,j]).any():raise ArithmeticError('CX decreases')
        if ok and j and np.all(arr[:2,j-1]<=top[:2]):raise ArithmeticError('Earlier feasible budget')
        cents=100+100*j//scale
        row=dict(policy=key,feasible=int(ok),factor=cents/100,limit_address=top[0],limit_joint=top[1],
                 previous_address=arr[0,j-1] if j else '',previous_joint=arr[1,j-1] if j else '',
                 address=arr[0,j],joint=arr[1,j],cx=arr[4,j],reads=arr[3,j],phases=arr[2,j],checks=arr[5,j],
                 saved_pct=100*(1-arr[4,j]/top[4]) if ok else '',
                 extra_reads_pct=100*(arr[3,j]/top[3]-1) if ok else '',
                 **eligibility(hist,cents))
        rows.append(row)
    return rows

def evaluate(inputs,coarse,dense,out,groups):
    out.mkdir(exist_ok=True,parents=True)
    all_rows=[]
    headline=[]
    audit=[]
    transfer=[]
    traces=[]
    curves={}
    sizes=[]
    choices={}
    for g in groups:
        hist,calls,integer,fine=get_cohort(inputs,g,coarse,dense)
        info=dict(group=g,lists=COHORTS[g][0],calls=calls,
                  min_n=min(int(np.flatnonzero(row)[0]) for row in hist.values()),
                  max_n=max(int(np.flatnonzero(row)[-1]) for row in hist.values()))
        for d,bins in hist.items():
            sizes.extend(dict(group=g,d=d,n=int(n),calls=int(bins[n])) for n in np.flatnonzero(bins))
        curves[g]=integer
        for ref in [20,16,12]:
            base=grid_results(hist,calls,integer,ref,1)
            if fine is not None:
                check=grid_results(hist,calls,{k:v[:,::100] for k,v in fine.items()},ref,1)
                for u,v in zip(base,check,strict=True):
                    if (u['feasible'],u['factor'])!=(v['feasible'],v['factor']):
                        raise ArithmeticError((g,ref,u['policy'],'Inconsistent integer budget'))
            for tag,scale,results in [('integer',1,base)]+([('hundredth',100,grid_results(hist,calls,fine,ref,100))] if fine else []):
                all_rows.extend([{**info,'grid':tag,'reference':ref,**r} for r in results])
                by_key={r['policy']:r for r in results}
                ordered=sorted((r for r in results if r['feasible']),key=lambda r:r['cx'])
                adaptive=by_key['adaptive2']
                if not adaptive['feasible']:raise ArithmeticError('Adaptive budget not in grid')
                alternative=next(r for r in ordered if r['policy']!='adaptive2')
                static=next(r for r in ordered if r['policy'].startswith(('fixed','hold')))
                f=by_key['fixed21']
                a=(integer if scale==1 else fine)['adaptive2'][:,scale*(ref-1)]
                line=dict(**info,grid=tag,reference=ref,best=ordered[0]['policy'],alternative=alternative['policy'],
                          static=static['policy'],fixed_factor=f['factor'],adaptive_factor=adaptive['factor'],
                          fixed_address_bn=1e9*f['address']/calls,adaptive_same_address_bn=1e9*a[0]/calls,
                          adaptive_address_bn=1e9*adaptive['address']/calls,
                          fixed_joint_bn=1e9*f['joint']/calls,adaptive_same_joint_bn=1e9*a[1]/calls,
                          adaptive_joint_bn=1e9*adaptive['joint']/calls,
                          fixed_cx=f['cx'],adaptive_cx=adaptive['cx'],fixed_reads=f['reads'],adaptive_reads=adaptive['reads'],
                          saved_pct=adaptive['saved_pct'],extra_reads_pct=adaptive['extra_reads_pct'],
                          save_next_pct=100*(1-adaptive['cx']/alternative['cx']),
                          save_static_pct=100*(1-adaptive['cx']/static['cx']),
                          still_eligible=adaptive['still_eligible'],remain_pct=100*adaptive['still_eligible']/calls,
                          scan=adaptive['scan'],allowance=adaptive['allowance'],rechecked=adaptive['rechecked'])
                headline.append(line)
                print(g,ref,tag,'best',line['best'],line['adaptive_factor'],'fixed %.4f next %s %.4f reads %.3f'%
                      (line['saved_pct'],line['alternative'],line['save_next_pct'],line['extra_reads_pct']))
            if ref!=20:continue
            choices[g]={r['policy']:r for r in base}
            for r in base:
                name=r['policy']
                j=int(r['factor'])-1
                x=integer[name]
                # Publish the selection curve through the first feasible F, plus
                # F=20. Far beyond the crossing, tiny tails can be below roundoff.
                for i in sorted(set(range(j+1))|{19}):
                    traces.append(dict(group=g,policy=name,factor=i+1,calls=calls,address=x[0,i],joint=x[1,i],
                                       phases=x[2,i],reads=x[3,i],cx=x[4,i],checks=x[5,i],
                                       feasible=int(np.all(x[:2,i]<=integer['fixed21'][:2,19]))))
                resid=float(np.max(np.abs(x[-1]/calls-1)))
                if resid>1.e-8:raise ArithmeticError((g,name,'mass',resid))
                if np.min(x[:2,:j+1])<-1e-10*calls:raise ArithmeticError('Negative error probability')
                if np.max((x[1,:j+1]-x[0,:j+1])/calls)>1.e-10:raise ArithmeticError('Joint error too large')
                if not fine:continue
                alt=fine[name][:,::100]
                compared=first_pass(alt,fine['fixed21'][:,1900])
                if compared!=(j if r['feasible'] else None):
                    raise ArithmeticError((g,name,'Numerically ambiguous selection',r['factor'],compared))
                at=[max(0,j-1),j,19]
                ratio=max(x[0,j]/r['limit_address'],x[1,j]/r['limit_joint'])
                prev=max(x[0,j-1]/r['limit_address'],x[1,j-1]/r['limit_joint'])
                gap=(1-ratio if r['feasible'] else ratio-1) if name!='fixed21' else prev-1
                diff=np.max(abs(alt[:2,at]-x[:2,at]))/calls
                rel_cx=float(np.max(abs(alt[4,at]/x[4,at]-1)))
                rel_reads=float(np.max(abs(alt[3,at]/x[3,at]-1)))
                # The alternatives use different periods and radii. Compare
                # endpoint budgets and classify *all* earlier integer budgets.
                near=0.0
                if gap<0 or rel_cx>2e-5 or rel_reads>2e-5:
                    raise ArithmeticError((g,name,'stability',rel_cx,rel_reads,gap))
                if name!='fixed21':
                    # Compare both sides of the decision boundary. A rank
                    # never gets privileged access to a budget on its own.
                    ratio_series=np.max(x[:2,:j+1]/integer['fixed21'][:2,19,None],axis=0)
                    alt_series=np.max(alt[:2,:j+1]/fine['fixed21'][:2,1900,None],axis=0)
                    if (np.any((ratio_series<=1)!=(alt_series<=1)) or
                        np.any(abs(ratio_series-1)<=abs(alt_series-ratio_series))):
                        raise ArithmeticError((g,name,'Unstable crossing'))
                    gap=float(min(abs(ratio_series-1)))
                    near=float(max(abs(alt_series-ratio_series) / abs(ratio_series-1)))
                audit.append(dict(group=g,policy=name,factor=r['factor'],feasible=r['feasible'],mass_residual=resid,
                    close_abs_per_decision=diff,rel_cx=rel_cx,rel_reads=rel_reads,
                    previous_max_ratio=prev,selected_max_ratio=ratio,decision_margin=gap,max_fraction_of_margin=near))
    if 'blocks' in groups:
        for g in ('reserved','ampds52','r1hz'):
            if g not in groups:continue
            ref=curves[g]['fixed21'][:2,19]
            for key,r in choices['blocks'].items():
                if not r['feasible']:continue
                j=int(r['factor'])-1
                v=curves[g][key][:,j]
                transfer.append(dict(group=g,policy=key,factor=j+1,feasible=int(np.all(v[:2]<=ref)),
                       missed_address_limit=int(v[0]>ref[0]),missed_state_limit=int(v[1]>ref[1]),
                       cx=v[4],reads=v[3],save_vs_fixed_pct=100*(1-v[4]/curves[g]['fixed21'][4,19])))
    for name,rows in [('sizes',sizes),('summary',headline),('policies',all_rows),('calibration',traces),('stability',audit),
                      ('transfer',transfer)]:
        path=out/(name+'.csv')
        if rows:save(path,rows)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--inputs',type=Path,default=DEFAULT_ROOT/'inputs')
    ap.add_argument('--coefficients',type=Path,default=DEFAULT_ROOT/'coefficients')
    ap.add_argument('--dense',type=Path,default=DEFAULT_ROOT/'dense')
    ap.add_argument('--skip-dense',action='store_true')
    ap.add_argument('--out',type=Path,default=DEFAULT_ROOT/'report')
    ap.add_argument('--groups',nargs='+',choices=COHORTS,default=list(COHORTS))
    args=ap.parse_args()
    evaluate(args.inputs,args.coefficients,None if args.skip_dense else args.dense,args.out,args.groups)
