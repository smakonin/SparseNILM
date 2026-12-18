"""Recompute query savings and the screening thresholds from aggregate counts.

Only the Python standard library is needed. This is a check on reported
outputs. See QUERY_TARGET.md for regenerating them from the fitted models.
"""
from collections import Counter, defaultdict
import csv
from fractions import Fraction
from functools import lru_cache
import math
import json
from statistics import median
from pathlib import Path


def records(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))


@lru_cache(maxsize=None)
def charge(n,sq):
    if n<2:return n
    d=2**((n-1).bit_length())
    t=sq*d
    floor=math.isqrt(int(t))
    return floor+int(floor**2<t)+1


def projected(h,sq,price=Fraction(1),setup=0):
    base=raw=q=k=0
    for n,m in h.items():
        base+=n*m
        b=charge(n,sq)
        if n>1 and setup+price*b<n:
            q+=b*m
            k+=m
        else:raw+=n*m
    return base,raw,q,k,1-Fraction(raw+price*q+setup*k,base)


def check(folder,large,other=None):
    if not __debug__:raise RuntimeError('Use Python without -O.')
    def read(name):return records(folder/(name+'.csv'))
    def repeat(name):
        if other is None:return read('repeat_'+name)
        return records(other/(name+'.csv'))
    def same(a,b):return math.isclose(float(a),float(b),abs_tol=1e-10,rel_tol=1e-11)
    families={'original','blocks','reserved','ampds52','r1hz'}
    groups=defaultdict(Counter)
    counts=defaultdict(Counter)
    for v in read('list_sizes'):
        g=v['group']
        n=int(v['n'])
        assert g in families and n>=0 and int(v['distinct'])<=int(v['count'])
        for b,x,y in [('fresh','count','reads'),('cached','distinct','distinct_reads')]:
            w,r=int(v[x]),int(v[y])
            assert 0<w and (w if n else 0)<=r<=n*w
            for k in [v['case'],'all']:
                groups[g,k,b][n]+=w
                counts[g,k,b][n]+=r
    work=read('workloads')
    assert len(groups)==len(work) and set(groups)=={(r['group'],r['case'],r['basis']) for r in work}
    for v in work:
        key=v['group'],v['case'],v['basis']
        h=groups[key]
        base,raw,q,num,save=projected(h,441)
        assert [base,raw,q,num]==[int(v[c]) for c in ['baseline','scanned21','quantum_units21','calls21']]
        assert same(100*save,v['saving21_pct'])
        assert same(100*projected(h,441,Fraction(2))[4],v['double21_pct'])
        assert projected(h,441,Fraction(v['max_price_for_quarter']))[4]==Fraction(1,4)
        assert projected(h,400)[3]==int(v['calls20'])
        assert same(100*projected(h,400)[4],v['saving20_pct'])
        r=sum(counts[key].values())
        c=sum((n-1)*w for n,w in h.items() if n)
        rq=sum(counts[key][n] for n in h if n>charge(n,441))
        cq=sum((n-1)*w for n,w in h.items() if n>charge(n,441))
        assert [c,r,cq,rq]==[int(v[k]) for k in ('coarse_checks','full_reads','selected_checks','selected_reads')]
        if cq:assert same(cq*float(v['coarse_price_for_parity'])+rq,q)
        if v['coarse_price_for_quarter']:
            t=float(v['coarse_price_for_quarter'])
            assert same(cq*t+rq-q,(c*t+r)/4)
        assert same(100*(cq+2*rq-2*q)/(c+2*r),v['saving_at_half_coarse_price_pct'])
    allrows={(v['group'],v['basis']):v for v in work if v['case']=='all'}
    assert len(allrows)==10
    assert int(allrows['blocks','cached']['full_reads'])==180261
    expected={'original':(29.93,27.55),'blocks':(1.59,1.54),'reserved':(2.29,2.07),
              'ampds52':(.33,.22),'r1hz':(.53,.28)}
    for g in families:
        assert tuple(round(float(allrows[g,b]['saving21_pct']),2) for b in ['fresh','cached'])==expected[g]
    cuts=read('selection')
    assert len(cuts)==10
    for row in cuts:
        g,b=row['group'],row['basis']
        gram=groups[g,'all',b]
        goal=(int(allrows[g,b]['baseline'])+3)//4
        # An independent scan over the individual benefits gives a lower
        # bound on calls for any subset at the same unit charge.
        bvec=sorted((n-charge(n,441) for n,c in gram.items() if n>charge(n,441)
                     for _ in range(c)),reverse=True)
        assert bool(int(row['feasible']))==(sum(bvec)>=goal)
        if sum(bvec)<goal:continue
        k=int(row['minimum_calls'])
        assert sum(bvec[:k-1])<goal<=sum(bvec[:k])
        d=bvec[k-1]
        assert d==int(row['threshold']) and bvec.count(d)==int(row['ties'])
        assert sum(x>=d for x in bvec)==int(row['calls'])
        assert sum(x for x in bvec if x>=d)==int(row['saved'])
        assert same(100*int(row['saved'])/int(row['baseline']),row['saving_pct'])
    assert [int(cuts[0][k]) for k in ('threshold','minimum_calls','calls','saved')]==[590,52987,53808,50060503]
    if large is not None:
        cutrisk=read('selection_errors')
        assert len(cutrisk)==4 and all(int(v['calls'])==53808 for v in cutrisk)
        for s in ['128','192']:
            ref,proposed=[v for v in cutrisk if v['setting']==s]
            assert ref['policy']=='fixed21' and proposed['policy']=='adaptive2'
            assert all(float(proposed[x])<=float(ref[x]) for x in ['address','joint'])
        for x,y in zip(cutrisk[:2],cutrisk[2:],strict=True):
            for col in ('address','joint','cx','reads'):
                assert math.isclose(float(x[col]),float(y[col]),rel_tol=1e-4)
        print('Checked the smallest call budget, all ties at the cutoff and the two error limits.')
        screened=records(large/'rescreen.csv')
        assert {v['group'] for v in screened}==families and len(screened)==5
        for v in screened:
            g=v['group']
            assert v['calls']==allrows[g,'fresh']['calls21']
            assert v['lists']==allrows[g,'cached']['calls21']
            assert v['passed']=='1'
            assert all(float(v['adaptive_'+x])<=float(v['fixed_'+x]) for x in ('address','joint'))
    proj=read('projection')
    assert len(proj)==22
    look={}
    for v in proj:
        h=groups[v['group'],'all','fresh']
        z=projected(h,Fraction(v['factor_squared']),Fraction(v['exact_price']))
        assert z[:4]==tuple(int(v[k]) for k in ['baseline','scanned','quantum_units','calls'])
        assert z[4]==Fraction(v['exact_saving']) and same(z[4]*100,v['saving_pct'])
        look[v['group'],v['scenario']]=v
    for v in read('boundaries'):
        h=groups[v['group'],'all',v['basis']]
        sq=Fraction(v['factor_squared'])
        s=int(v['setup'])
        assert projected(h,441,Fraction(v['exact_price']),s)[4]==Fraction(1,4)
        assert projected(h,sq,setup=s)[4]>=Fraction(1,4)>projected(h,sq+Fraction(1,10**12),setup=s)[4]
        assert int(v['first_n_at_unit_zero_setup'])==898 and max(h)==int(v['max_n'])
    assert next(n for n in range(2,2049) if charge(n,441)*4<=3*n)==898
    for v in read('growth'):
        h=groups[v['group'],'all',v['basis']]
        k=int(v['candidate_multiplier'])
        z=projected({(n*k if n>1 else n):w for n,w in h.items()},441,Fraction(v['price']))
        assert z[:4]==tuple(int(v[c]) for c in ['baseline','scanned','quantum_units','selected'])
        assert same(z[4]*100,v['saving_pct'])
    print('Checked both caching policies, the classical screen and the 25% conditions.')
    errors=read('errors')
    assert len(errors)==44
    for a,b in zip(errors,repeat('errors'),strict=True):
        key=a['group'],a['scenario']
        assert a['calls']==look[key]['calls'] and same(a['saving_pct'],look[key]['saving_pct'])
        for col in ['group','scenario','policy','lists','calls','meets_limits','adaptive21_meets']:
            assert a[col]==b[col]
        for v in (a,b):
            for prefix,field in [('', 'meets_limits'),('adaptive21_', 'adaptive21_meets')]:
                ok=all(float(v[prefix+k])<=float(v['fixed20_'+k]) for k in ('address','joint'))
                assert int(ok)==int(v[field])
            assert 0<=float(v['joint'])<=float(v['address'])
        for col in ['address','joint','fixed20_address','fixed20_joint','adaptive21_address','adaptive21_joint']:
            assert abs(float(a[col])-float(b[col]))<1e-8
        assert same(a['cx'],b['cx'])
        if a['policy']=='adaptive2':
            if a['scenario'] in ['rounded_11.75','common_10.5','largest_factor']:
                assert all(float(a[k])>float(a['fixed20_'+k]) for k in ('address','joint'))
            if a['scenario'] in ['matched_budget','price_at_21','half_price_at_21']:
                assert int(a['meets_limits'])
    current=read('current')
    assert len(current)==6
    for a,b in zip(current,repeat('current'),strict=True):
        for col in ['group','selected_at','factor','calls','lists','actual_dA','absolute_error_dA','predictions']:
            assert a[col]==b[col]
        assert a['calls']==look[a['group'],a['selected_at']]['calls']
        for v in (a,b):
            base=int(v['actual_dA'])
            delta=-50*float(v['expected_delta_absolute_error_dA'])/base
            bound=50*float(v['expected_distance_dA'])/base
            assert abs(delta)<=bound and same(delta,v['delta_accuracy_pp']) and same(bound,v['absolute_bound_pp'])
            acc=100-50*int(v['absolute_error_dA'])/base
            assert same(acc,v['integer_accuracy_pct']) and same(acc+delta,v['expected_accuracy_pct'])
        for col in ('delta_accuracy_pp','absolute_bound_pp'):
            assert abs(float(a[col])-float(b[col]))<1e-9
    print('Checked the error decisions and current estimates with both inversion settings.')

    if other is None:
        check_timings(folder,allrows)
        check_timings(folder/'timing_repeat',allrows)


def check_timings(folder,allrows):
    machine=json.loads((folder/'classical_platform.json').read_text())
    reps=int(machine['blocks'])*4
    panels=defaultdict(list)
    schedule=Counter()
    calls={}
    for r in records(folder/'classical_trials.csv'):
        k=r['group'],r['basis'],r['case']
        calls[k]=int(r['calls'])
        schedule[k+(int(r['trial']),int(r['position']))]+=1
        panels[k+(r['method'],)].append(int(r['ns']))
    assert len(calls)==110 and len(schedule)==len(calls)*4*reps
    assert set(schedule.values())=={1}
    assert all(len(v)==reps and min(v)>0 for v in panels.values())
    values=records(folder/'classical_summary.csv')
    assert len(values)==40
    for v in values:
        g,b=v['group'],v['basis']
        cases=[k for k in calls if k[:2]==(g,b)]
        assert len(cases)==int(v['models']) and int(v['trials_per_model'])==reps
        assert sum(calls[k] for k in cases)==int(allrows[g,b]['decisions'])
        timed=lambda method:sum(median(panels[k+(method,)]) for k in cases)
        t=timed(v['method'])
        assert abs(t*1e-6-float(v['ms']))<1e-8
        assert abs(t/timed('sum_two_words')-float(v['ratio']))<1e-10
    print('Checked the classical timing summaries for all 55 fits and both caching policies.')


if __name__=='__main__':
    root=Path(__file__).resolve().parent/'evidence'
    check(root/'query_target',root/'large')
