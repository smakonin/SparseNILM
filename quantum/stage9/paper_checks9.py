"""Check the manuscript's tables and plotted numbers offline using the archived records.

Run this file without arguments from the extracted Online Resource. Uses
only the Python standard library. The data in reported.json were extracted
from the manuscript source. The values below are independently read or
recomputed from records, as indicated in LARGE_REPLAY.md. The full solver
and circuit tests are separate from this check of the reported results.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

if not __debug__:
    raise SystemExit('Run this audit without -O so all checks are enabled.')
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--stage',type=Path,default=Path(__file__).resolve().parent)
parser.add_argument('--reported',type=Path)
parser.add_argument('--large',type=Path)
parser.add_argument('--skip-checksums',action='store_true',help='Use only for a development tree.')
args=parser.parse_args()
args.stage=args.stage.resolve()
root=args.stage.parent
ev=args.stage/'evidence'
fb=args.stage/'pilot/feedback'
large=args.large or ev/'large'
if not args.skip_checksums:
    directory=root.parent
    entries=(directory/'SHA256SUMS').read_text().splitlines()
    for entry in entries:
        digest,name=entry.split('  ',1)
        path=(directory/name).resolve()
        if not path.is_relative_to(directory.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError(f'Checksum failure for {name}')
    print('Verified',len(entries),'checksums.')
report=json.loads((args.reported or ev/'reported.json').read_text())
tables=report['tables']
figures=report['figures']


def read(path):
    with path.open(newline='',encoding='utf-8') as h:
        return list(csv.DictReader(h))


def total(rows,key):
    return sum(int(x[key]) for x in rows)


def table(k):
    return tables[k]


counter=0
def expect(a,b):
    global counter
    assert len(a)==len(b),(a,b)
    for x,y in zip(a,b):
        if type(y)==float:expected=('%.'+str(len(x.split('.')[1]) if '.' in x else 0)+'f')%y
        else:expected=str(y)
        assert x==expected,(a,b,x,expected)
        counter+=1
meta=json.loads((root/'inputs/manifest.json').read_text())['cases']
for i,(label,tr,n,seeds) in enumerate(table('splits')):
    if i<2:
        keep=['paper_','week_'][i]
        ms=[v for k,v in meta.items() if k.startswith(keep)]
        assert len(ms)==5 and all(v['training_rows']==int(tr) for v in ms)
        check=total(read(root/'inputs'/('paper.csv' if i==0 else 'week.csv')),'frequency')
        expect([n.split()[-1],seeds],[check,4])
    else:
        base=ev if i==2 else ev/'reserved'
        files=read(base/'forward_manifest.csv')
        assert len(files)==(15 if i==2 else 5)
        assert {int(r['train_end_exclusive'])-int(r['train_start']) for r in files}=={int(tr)}
        for r in files:
            expect([n.split()[-1],seeds],[int(r['test_end_exclusive'])-int(r['test_start']),2])
pairs=read(ev/'robust_pairs.csv')
for row,key in zip(table('original'),['fixed21','adaptive4','plus_fixed21','plus_fixed12','plus4','plus2'],strict=True):
    keep=[r for r in pairs if r['policy']==key]
    assert len(keep)==40
    expect(row[1:],[20 if key.startswith('plus') else 16,total(keep,'cx')/1e12,total(keep,'fine_reads')/1e6,total(keep,'address_misses'),total(keep,'joint_changes')])
risk=read(ev/'exact4.csv')
for row,key in zip(table('risk'),['fixed21','hold2','hold7','adaptive4','adaptive2'],strict=True):
    vals=sorted([r for r in risk if r['case']=='all' and r['policy']==key],key=lambda r:r['factor'])
    expect(row[1:],[float(r[k]) for k in ('expected_address_misses','expected_joint_changes') for r in vals])
matches=read(ev/'matched4.csv')
for row,r in zip(table('ceilings'),matches,strict=True):
    expect(row[1:],[int(r['factor']),float(r['address']),float(r['joint']),float(r['cx'])/1e6,float(r['reads'])/1e3])
assert len(matches)==13 and all(z['meets_both']=='1' for z in matches)
best,second=sorted(matches,key=lambda r:float(r['cx']))[:2]
base=matches[0]
assert (best['policy'],second['policy'],base['policy'])==('adaptive2','hold2reset','fixed21')
fwd=read(ev/'forward.csv');res=read(ev/'reserved/forward.csv')
for row,key in zip(table('forward'),['fixed21','fixed12','hold2','hold2reset','hold3','hold4','hold5','hold6','hold7','hold8','hold12','jump2','adaptive4','adaptive2'],strict=True):
    s=[r for r in fwd if r['policy']==key]
    z=[r for r in res if r['policy']==key]
    expect(row[1:],[total(s,'cx')/1e9,total(s,'search'),total(z,'cx')/1e9,total(z,'search'),total(s,'joint_changes')])
for row,r in zip(table('ties'),read(ev/'integer_gaps.csv'),strict=True):
    block,loads=r['case'].split('_')
    expect(row,[int(block[-1])+1,loads,'%.1f to %.1f'%(int(r['previous'])/10,int(r['current'])/10),r['freq'],int(float(r['float_gap_ulps'])),r['integer_gap']])
paths=read(ev/'paths.csv')
for row,key in zip(table('paths'),['fixed24','fixed16','adaptive4','adaptive2'],strict=True):
    output=[]
    for mode in ('interior','terminal'):
        keep=[r for r in paths if r['policy']==key and r['mode']==mode]
        assert total(keep,'paths_changed')==0
        output.extend([total(keep,'cx')/1e9,total(keep,'address_misses')])
    expect(row[1:],output)
fez=read(ev/'hardware/counts.csv')
for row in table('fez'):
    xs,precision=row[:2]
    case=int(round(float(xs.split()[0])*10))
    rr={r['mode']:r for r in fez if int(r['case'])==case and precision==r['f']}
    r=rr['specialized']
    num=lambda k:rr[k]['n'+format(int(r['probe']),'02b')]
    expect(row[2:],[num('specialized'),'%.2f--%.2f'%(100*float(r['lower']),100*float(r['upper'])),num('uniform'),num('point')])
ds=read(fb/'summary.csv')
for i,row in enumerate(table('dynamic')):
    case='paper_02' if i<4 else 'week_19'
    a=['adaptive','hold2','uniform','point'][i%4]
    rr={r['scope']:r for r in ds if r['case']==case and r['arm']==a}
    r=rr['conflict_no_win']
    expect(row[2:],[r['win']+'/'+r['n'],100*float(r['win_rate']),'%.2f--%.2f'%(100*float(r['win_lo']),100*float(r['win_hi'])),100*float(rr['all']['win_rate'])])
scale=read(ev/'scaling.csv')
for row,r in zip(table('scale'),scale[:5],strict=True):
    expect(row,[int(r['case'].split('_')[1]),int(r['states']),float(r['mean']),int(r['largest']),float(r['saved_pct']),float(r['cache_saved_pct']),float(r['double_pct'])])
p=read(ev/'ambiguity.csv');v=read(ev/'timing_of_first_promotion.csv')
for row,k in zip(table('promotion')[:3],[('paper','week'),('block0','block1','block2'),('block3',)],strict=True):
    keep=[r for r in p if r['f']=='2' and r['padded']=='all' and r['case'].startswith(k)]
    rep=[r for r in v if r['case'].startswith(k)]
    n=total(rep,'runs')
    expect(row[1:],[n]+[100*sum(float(r[col]) for r in d)/total(d,den) for col in ('before','after') for d,den in ((keep,'calls'),(rep,'runs'))])
homes=ev/'households'
for home in ['r1hz','ampds52']:
    zs=read(homes/home/'summary.csv')
    for r in zs:
        if r['block']!='all':continue
        n=r['group']
        if n=='matched':
            ix,prefix=(5,['R1Hz','---']) if home=='r1hz' else (6,['AMPds','---'])
        elif home=='r1hz' and n.startswith('n'):
            p=int(n[1:])
            ix,prefix=[2,5,10,15,18].index(p),[p,int(r['states'])]
        else:continue
        raw=[s for s in read(homes/home/'forward.csv') if s['loads']!='19' and
             (n=='matched' or int(s['loads'])==int(n[1:]))]
        def quantity(method,field):
            return total([s for s in raw if s['policy']==method],field)
        fixed=quantity('fixed21','cx')
        a=quantity('adaptive2','cx')
        assert not quantity('adaptive2','address_misses') and not quantity('fixed21','address_misses')
        expect(table('home')[ix],prefix+[float(r[col]) for col in ['median','close_pct','early_pct']]+
               [100*(1-a/quantity(key,'cx')) for key in ['fixed21','hold7','hold6']]+
               [100*(quantity('adaptive2','fine_reads')/quantity('fixed21','fine_reads')-1)])
        if n=='matched':
            assert quantity('hold6','address_misses')==quantity('hold7','address_misses')==int(home=='r1hz')
            viable=[key for key in {s['policy'] for s in raw} if key not in ('adaptive2','fixed12')
                    and not quantity(key,'address_misses')]
            assert min(viable,key=lambda key:quantity(key,'cx'))=='adaptive4'
            before=read(homes/home/'ambiguity.csv')
            after=read(homes/home/'timing_of_first_promotion.csv')
            keep=[s for s in before if s['f']=='2' and s['padded']=='all' and not s['case'].endswith('_19')]
            sample=[s for s in after if not s['case'].endswith('_19')]
            pos=4 if home=='r1hz' else 3
            expect(table('promotion')[pos][1:],[total(sample,'runs')]+
                   [100*sum(float(s[col]) for s in d)/total(d,den)
                    for col in ('before','after') for d,den in ((keep,'calls'),(sample,'runs'))])
assert len(table('home'))==7 and len(tables)==15


# At each integer F, test both error limits using totals with full precision.
# Reconstruct the winner from the curve, including earlier rejected budgets.
labels={'ampds52':'AMPds 52 d','r1hz':'R1Hz 52 d','original':'Original ten',
        'blocks':'Blocks 1--3','reserved':'Block 4'}
keys=['adaptive2','adaptive4','jump2','fixed21','hold12','hold8','hold7','hold6',
      'hold5','hold4','hold3','hold2','hold2reset']
results=read(large/'policies.csv')
policy={(r['group'],r['policy']):r for r in results if r['grid']=='integer' and r['reference']=='20'}
groups=[g for g in labels if (g,'fixed21') in policy]
assert len(groups)==5
curves={(r['group'],r['policy'],int(r['factor'])):r for r in read(large/'calibration.csv')}
assert len(policy)==13*len(groups)
def permits(row,base):
    return all(float(row[k])<=float(base[k]) for k in ('address','joint'))
for g in groups:
    reference=curves[g,'fixed21',20]
    candidates=[]
    for key in keys:
        r=policy[g,key]
        f=int(float(r['factor']))
        first=None
        for j in range(1,f+1):
            trial=curves[g,key,j]
            assert int(trial['feasible'])==int(permits(trial,reference))
            if permits(trial,reference) and first is None:first=j
        assert first==(f if r['feasible']=='1' else None)
        assert first is not None or f==80
        for col in ['cx','reads','joint','address','checks','phases']:
            assert float(r[col])==float(curves[g,key,f][col])
        if first is not None:candidates.append((float(r['cx']),key))
    assert [v[1] for v in sorted(candidates)[:2]]==['adaptive2','adaptive4']
    assert float(policy[g,'adaptive2']['factor'])==21
    assert float(policy[g,'fixed21']['factor'])==20
    same=curves[g,'adaptive2',20]
    assert all(float(same[k])>float(reference[k]) for k in ('address','joint'))
    calls=int(reference['calls'])
    num_lists=int(policy[g,'fixed21']['lists'])
    assert calls==int(policy[g,'fixed21']['calls'])
    if g in ['ampds52','r1hz']:
        bins=read(homes/g/'sizes.csv')
        def screen(f):
            return [s for s in bins if not s['case'].endswith('_19') and
                    int(s['n'])>math.ceil(f*math.sqrt(1<<(int(s['n'])-1).bit_length()))+1]
        assert total(screen(20),'count')==calls
        assert total(screen(20),'distinct')==num_lists
        assert total(screen(21),'count')==int(policy[g,'adaptive2']['still_eligible'])
    else:
        patterns={'original':('paper_','week_'),'blocks':('block0_','block1_','block2_'),'reserved':('block3_',)}
        cases=[r for r in scale if r['case'].startswith(patterns[g])]
        assert total(cases,'eligible')==calls
        assert total(cases,'cache_eligible')==num_lists
    counts=[r for r in read(large/'sizes.csv') if r['group']==g]
    assert all(int(s['d'])==1<<(int(s['n'])-1).bit_length() for s in counts)
    def screened(row,f):
        return int(row['n'])>math.ceil(f*math.sqrt(int(row['d'])))+1
    assert total(counts,'calls')==calls==total([r for r in counts if screened(r,20)],'calls')
    assert total([r for r in counts if screened(r,21)],'calls')==int(policy[g,'adaptive2']['still_eligible'])
    a=curves[g,'adaptive2',21]
    expect(table('largeerror')[groups.index(g)],[labels[g],num_lists,calls]+
           [float(r[k])*1e9/calls for r in (reference,same,a) for k in ('address','joint')])
    c=float(a['cx'])
    expect(table('largecost')[groups.index(g)],[labels[g],float(reference['cx'])/1e9,c/1e9,
           100*(1-c/float(reference['cx'])),100*(1-c/float(policy[g,'adaptive4']['cx'])),
           100*(float(a['reads'])/float(reference['reads'])-1),int(policy[g,'adaptive2']['still_eligible'])])
assert len(table('largeerror'))==len(table('largecost'))==len(groups)
# Re-evaluate all 78 budget choices directly from the two calibration files.
# Check the values of the regression table and the complete saved comparison.
from fractions import Fraction
from collections import defaultdict
grids=defaultdict(dict)
for record in read(ev/'matched4_curve.csv')+read(large/'calibration.csv'):
    work=record.get('group','four')
    prefix='exact_' if work=='four' else ''
    key=(work,record['policy'])
    factor=int(record['factor'])
    assert factor not in grids[key]
    grids[key][factor]=tuple(Fraction(record[prefix+axis]) for axis in ('address','joint'))
choices=read(ev/'decisions.csv')
assert len(choices)==len(grids)==78
assert set(grids)=={(row['workload'],row['policy']) for row in choices}
changed=[]
for row in choices:
    work,pol=row['workload'],row['policy']
    grid=grids[work,pol]
    al,sl=grids[work,'fixed21'][20]
    assert al>0 and sl>0
    fa=min((f for f,(x,y) in grid.items() if x<=al),default=None)
    fs=min((f for f,(x,y) in grid.items() if y<=sl),default=None)
    fboth=min((f for f,(x,y) in grid.items() if x<=al and y<=sl),default=None)
    assert set(range(1,(fboth or 80)+1))<=set(grid)
    assert fs==fboth
    def printed(v):
        return '' if v is None else str(v)
    assert [row[k] for k in ('F_address','F_state','F_both')]==[printed(v) for v in (fa,fs,fboth)]
    assert row['address_only_changes_choice']==str(int(fa!=fboth))
    assert [row[k] for k in ('address_limit','state_limit')]==[format(float(v),'.16g') for v in (al,sl)]
    comparisons=['','','','']
    if fa is not None:
        x,y=grid[fa]
        ratios=[100*float(x/al),100*float(y/sl)]
        comparisons=[format(v,'.6f') for v in ratios]+[format(float(v),'.16g') for v in (x,y)]
    assert [row[k] for k in ('address_pct','state_pct','address_at_Fa','state_at_Fa')]==comparisons
    if fa!=fboth:
        assert pol in ('hold2','hold3','hold4') and fa is not None and fboth is not None
        label={'four':'Four entries','ampds52':'AMPds 52 d'}[work]
        changed.append([label,'Hold '+pol[4:],fa,*ratios,fboth])
assert len(changed)==len(table('regression'))==4
for row,values in zip(table('regression'),changed,strict=True):
    expect(row,values)
print('Checked all 78 regression decisions, including the four differences in Table 15.')
print('Checked',counter,'fields, including split checks, in all 15 tables.')

fx=fwd+res
for index,n in enumerate([2,5,10,15,19]):
    row=figures['3'][index]
    def cost(k,b):
        return total([r for r in fx if r['loads']==str(n) and r['block']==str(b) and r['policy']==k],'cx')
    expect(row,[100*(1-cost('adaptive2',b)/cost(k,b)) for k in ['fixed21','hold7'] for b in range(4)])
print('Checked all 40 plotted savings in Fig. 3.')
for j,(x,b) in enumerate([(39,2),(39,4),(43,2),(43,4)]):
    row=figures['5'][j]
    xs={r['mode']:r for r in fez if r['case']==str(x) and r['f']==str(b)}
    expect(row,[100*float(xs['specialized'][k]) for k in ('p','lower','upper')]+[100*float(xs[k]['p']) for k in ('uniform','point')])
print('Checked all 20 plotted values in Fig. 5.')



npoints=0
names=['Adaptive from 2','Adaptive from 4','Jump to 21','Fixed 21','Hold 12','Hold 8',
       'Hold 7','Hold 6','Hold 5','Hold 4','Hold 3','Hold 2','Hold 2 and reset']
for key,label,(name,amp,rh) in zip(keys,names,figures['7'],strict=True):
    assert label==name
    for ds,(value,point) in [('ampds52',amp),('r1hz',rh)]:
        r=policy[ds,key]
        if r['feasible']=='0':
            assert value=='---' and point is None and (ds,key)==('r1hz','hold2')
            continue
        ratio=float(r['cx'])/float(policy[ds,'fixed21']['cx'])
        expect([value],[ratio])
        assert abs(float(point)-(2.93+2.98*(ratio-.5)))<5.1e-7
        npoints+=1
assert npoints==25
print('Checked all 25 cost ratios, symbols and the infeasible entry in Fig. 7.')
check=[r for r in read(large/'transfer.csv') if r['policy']=='adaptive2']
assert len(check)==3 and all(r['factor']=='21' and r['feasible']=='1' for r in check)
failed={(r['group'],r['policy']) for r in read(large/'transfer.csv') if not int(r['feasible'])}
assert failed=={(g,k) for g in ('reserved','r1hz') for k in ('hold2','hold2reset')}
for r in read(large/'rescreen.csv'):
    assert int(r['calls'])==int(policy[r['group'],'adaptive2']['still_eligible'])
    assert all(float(r['adaptive_'+k])<=float(r['fixed_'+k]) for k in ('address','joint'))
    assert abs(100*(1-float(r['adaptive_cx'])/float(r['fixed_cx']))-float(r['saved_pct']))<1e-10
for ds in groups:
    rows=[r for r in read(large/'budget_vectors.csv') if r['group']==ds]
    assert len(rows)==13 and all(int(r['configs'])==(8632 if ds=='original' else 4317) for r in rows)
    assert all(float(r['earlier_min_ratio'])>1 and (float(r['risk_ratio'])<=1)==bool(int(r['feasible'])) for r in rows)
    prices=sorted((float(r['cx']),r['policy']) for r in rows if r['feasible']=='1')
    assert [p[1] for p in prices[:2]]==['adaptive2','adaptive4']
    expected={'ampds52':'2.80','r1hz':'3.34','original':'2.34','blocks':'2.61','reserved':'2.27'}[ds]
    assert f'{100*(1-prices[0][0]/prices[1][0]):.2f}'==expected
print('Checked integer budget selection, transfer, the stricter list screen and attainable budget pairs.')

for ds in ('ampds52','r1hz'):
    for tag,path in [('integer','policies'),('exhaustive','budget_vectors')]:
        search={r['policy']:r for r in read(large/(path+'.csv')) if r['group']==ds and
            (tag=='exhaustive' or (r['reference']=='20' and r['grid']==tag)) and r['feasible']=='1'}
        a,b=search['adaptive2'],search['adaptive4']
        value=(float(b['cx'])-float(a['cx']))/(float(a['reads'])-float(b['reads']))
        cross=min((float(r['cx'])-float(a['cx']))/(float(a['reads'])-float(r['reads']))
                  for r in search.values() if float(a['reads'])>float(r['reads']))
        assert value==cross
        expected={('integer','r1hz'):237870,('integer','ampds52'):250853,
                  ('exhaustive','r1hz'):119573,('exhaustive','ampds52'):105120}
        assert round(value)==expected[tag,ds]
checkpoint=read(large/'stability.csv')
assert len(checkpoint)==len(groups)*13 and all(float(r['max_fraction_of_margin'])<1 for r in checkpoint)
vectors=read(large/'vector_stability.csv')
assert len(vectors)==65
assert {(v['group'],v['policy']) for v in vectors}==set(policy)
assert all(max(float(r['ratio_change']),float(r['earlier_change']))<float(r['threshold_margin']) for r in vectors)
rational=read(large/'rational_audit.csv')
reference_vectors={(r['group'],r['policy']):r for r in read(large/'budget_vectors.csv')}
for v in vectors:
    ref=reference_vectors[v['group'],v['policy']]
    assert all(v[k]==ref[k] for k in ['budgets','feasible','configs'])
    assert all(0 <= float(v[k]) <= 2e-5 for k in ['rel_cx','rel_reads'])
assert {(r['group'],r['policy']) for r in vectors if r['feasible']=='0'}=={
    ('original','hold2'),('reserved','hold2'),('r1hz','hold2')}
print('Checked all 65 choices of attainable budgets at two numerical settings.')
assert total(rational,'budgets')==5200
assert max(float(r['max_abs_per_occurrence']) for r in rational if r['field'] in ('address','joint'))<1e-12
times=read(large/'time_audit.csv')
assert len(times)==72 and total(times,'budgets')==576
assert max(float(r['max_error_abs']) for r in times)<1.2e-14
gates=read(large/'circuits.csv')
assert len(gates)==414 and total(gates,'addresses')==806400
assert all(int(r['marks'])>=int(r['rank']) and int(r['cx'])>0 for r in gates)
print('Verified the read trade-offs and summaries of numerical and circuit checks.')

# Sensitivity to loading one complete score made by adding terms on the host.
one=read(large/'one_word.csv')
onewords={(r['group'],r['grid'],r['policy'],r['bits']):r for r in one}
assert len(one)==len(onewords)==104
for ds in ('ampds52','r1hz'):
    for grid in ('integer','exhaustive'):
        ref=(policy if grid=='integer' else reference_vectors)[ds,'fixed21']
        fixed=onewords[ds,grid,'fixed21','46' if grid=='integer' else '24']
        assert fixed['upper_squared']=='400'
        for k in ('address','joint','reads'):
            assert math.isclose(float(ref[k]),float(fixed[k]),rel_tol=1e-9,abs_tol=1e-12)
        for name in keys:
            p,q=[onewords[ds,grid,name,b] for b in ('46','24')]
            assert all(p[k]==q[k] for k in ('configs','feasible'))
            assert int(p['configs'])==(80 if grid=='integer' else 4317)
            if (ds,grid,name)!=('r1hz','exhaustive','hold4'):
                assert p['upper_squared']==q['upper_squared'] and p['budgets']==q['budgets']
                margin=float(p['earlier_min_ratio'])-1
                if name!='fixed21':
                    margin=min(margin,abs(1-float(p['risk_ratio'])))
                assert all(abs(float(p[k])-float(q[k]))<margin for k in ('risk_ratio','earlier_min_ratio'))
                assert all(abs(float(p[k])/float(q[k])-1)<=2e-5 for k in ('cx','reads'))
            for e in (p,q):
                lim=onewords[ds,grid,'fixed21',e['bits']]
                assert all(e['limit_'+k]==lim[k] for k in ('address','joint'))
                ratio=max(float(e[k])/float(e['limit_'+k]) for k in ('address','joint'))
                assert abs(ratio-float(e['risk_ratio']))<1e-9
                assert (ratio<=1)==bool(int(e['feasible'])) and float(e['earlier_min_ratio'])>1
        for bits in ('24','46'):
            p={k:onewords[ds,grid,k,bits] for k in keys}
            ranked=sorted((float(v['cx']),k) for k,v in p.items() if v['feasible']=='1')
            assert [k for _,k in ranked[:2]]==['adaptive2','adaptive4']
            vs4=100*(1-ranked[0][0]/ranked[1][0])
            expected4={'ampds52':('4.59','2.69'),'r1hz':('4.71','3.15')}
            assert f'{vs4:.2f}'==expected4[ds][int(grid=='exhaustive')]
            if grid=='integer':
                assert p['adaptive2']['upper_squared']=='441'
                vs21=100*(1-ranked[0][0]/float(p['fixed21']['cx']))
                added=100*(float(p['adaptive2']['reads'])/float(p['fixed21']['reads'])-1)
                assert (f'{vs21:.2f}',f'{added:.2f}')=={'ampds52':('26.14','4.89'),'r1hz':('26.45','4.31')}[ds]

# Keep both raw inversions and check the held four-bit threshold directly.
causal=read(large/'one_word_time.csv')
assert len(causal)==7 and all(r['group']=='r1hz' and int(r['lists'])==269 and
    int(r['calls'])==3534 and abs(float(r['mass'])-3534)<1e-8 for r in causal)
reference=causal[0]
assert reference['policy']=='fixed21' and (reference['d512'],reference['d1024'])==('453','640')
assert [(int(x['d512']),int(x['d1024'])) for x in causal[1:]]==[
       (911,1288),(911,1289),(912,1289),(912,1290),(913,1290),(913,1291)]
for row in causal[1:]:
    assert row['policy']=='hold4'
    risk=max(float(row[k])/float(reference[k]) for k in ('address','joint'))
    assert abs(risk-float(row['ratio']))<1e-13
chosen=next(x for x in causal[1:] if float(x['ratio'])<=1)
assert chosen['d512']=='913' and chosen['d1024']=='1290'
assert abs(float(causal[4]['ratio'])-1.0000005849366382)<1e-9
assert abs(float(chosen['ratio'])-0.9870625515314487)<1e-9
for bits in ['24','46']:
    ref=onewords['r1hz','exhaustive','fixed21',bits]
    boundary=onewords['r1hz','exhaustive','hold4',bits]
    compare=next(r for r in causal[1:] if boundary['budgets']=='512='+r['d512']+' 1024='+r['d1024'])
    for r,s in ((reference,ref),(compare,boundary)):
        assert all(abs(float(s[k])/float(r[k])-1)<2e-5 for k in ('address','joint','reads','cx'))
    assert float(boundary['cx'])>float(onewords['r1hz','exhaustive','adaptive4',bits]['cx'])
print('Held four-bit control on R1Hz, first passing pair by direct propagation:',
      chosen['d512'],chosen['d1024'])
one_gates=read(large/'one_word_circuits.csv')
assert len(one_gates)==270 and total(one_gates,'addresses')==211968
assert all(int(r['marks'])>=int(r['rank']) and int(r['cx'])>0 for r in one_gates)
print('Verified the stored-sum sensitivity in both houses at two numerical settings.')



for group,savings in [('ampds52',['31.07','32.67']),('r1hz',['31.94','33.54'])]:
    for ref,want in zip((12,16),savings,strict=True):
        subset=[r for r in results if r['group']==group and r['grid']=='integer'
                and int(r['reference'])==ref and r['feasible']=='1']
        best=min(subset,key=lambda r:float(r['cx']))
        base=next(r for r in subset if r['policy']=='fixed21')
        assert best['policy']=='adaptive2' and float(best['factor'])==ref+1
        assert permits(best,base)
        assert f"{100*(1-float(best['cx'])/float(base['cx'])):.2f}"==want
        if ref==12:assert round(1e6*float(base['address'])/int(base['calls']))==14
print('Checked both alternative reference budgets.')
ranks=read(large/'mark_counts.csv')
assert len(ranks)==108 and total(ranks,'live_ranks')==239051790
assert total(ranks,'lists')==22162*9 and total(ranks,'calls')==131673*9
assert len({(v['group'],v['d'],v['width']) for v in ranks})==108
for v in ranks:
    assert 0<=int(v['false_marks'])<=int(v['marks'])
    if v['width']=='21':assert int(v['false_marks'])==0
print('Checked the summary of 239,051,790 independent mark counts.')
# Load the sibling script by file path so the quick check also works with -I.
import runpy
runpy.run_path(str(args.stage/'query_check9.py'))['check'](ev/'query_target',large)
print('Offline paper audit passed. This did not refit models, rerun the solver or access an IBM service.')
