"""Rebuild aggregate results and cross-check the saved evidence, offline."""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

from forward9 import SCHEDULES


def verify(ok, message):
    if not ok:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def table(root, name):
    with (root/(name+'.csv')).open(newline='') as f:
        rows = list(csv.DictReader(f))
    verify(rows and all(None not in r for r in rows), name)
    return rows


def groups(rows, *fields):
    out = defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in fields)].append(r)
    return out


def total(rows, fields):
    return {k:sum(int(r[k]) for r in rows) for k in fields.split() if k in rows[0]}


def resources(rows):
    info = total(rows,'pairs unsupported singletons runs phases checks fine_reads queries '
                 'fallback raises switched reached_target target_used cx read_cx diffusion_cx '
                 'joint_changes encoding search address_misses search_changes encoding_changes '
                 'windows supported paths_changed ends_changed cpu_words cpu_groups')
    for r in rows:
        verify(int(r['queries'])==int(r['phases'])+int(r['checks']), 'query total')
        verify(int(r['fine_reads'])<=int(r['checks']), 'full reads')
        verify(int(r['cx'])>=int(r['diffusion_cx'])+int(r['read_cx']), 'CX total')
        if 'pairs' in r:
            verify(int(r['pairs'])==sum(int(r.get(k,0)) for k in
                   ('runs','unsupported','singletons','cpu_groups')), 'coverage')
    for k in ('capacity','peak'):
        info[k] = max(int(r[k]) for r in rows)
    return info


def forward(root, reserved):
    records = table(root,'forward_manifest')
    expected = {3} if reserved else {0,1,2}
    verify({int(r['block']) for r in records}==expected and len(records)==5*len(expected),'blocks')
    for r in records:
        b = int(r['block'])
        start = b*91*1440
        end = start+(77 if reserved else 84)*1440
        verify([int(r[k]) for k in ('train_start','train_end_exclusive','test_start','test_end_exclusive')]
               ==[start,end,end,end+10080] and end+10080<514464,'split')
        verify(sha(gzip.decompress((root/r['file']).read_bytes()))==r['model_sha256'],'model digest')
        verify(sha((root/f'test{b}.npy').read_bytes())==r['test_sha256'],'data digest')
    data = table(root,'forward')
    multi = groups(data,'block','loads','seed')
    expected_keys = {(r['block'],r['loads'],s) for r in records for s in ('20261221','20261222')}
    verify(set(multi)==expected_keys,'missing streams')
    for key, rows in multi.items():
        verify(sorted(r['policy'] for r in rows)==sorted(SCHEDULES),str(key))
        verify(len({(r['unsupported'],r['singletons'],r['runs']) for r in rows})==1,'support')
    by = {k:resources(rr) for (k,),rr in groups(data,'policy').items()}
    guards = table(root,'guard')
    for (k,),rr in groups(guards,'policy').items():
        g = total(rr,'rescans raw live changes cx')
        verify(len(rr)==len(multi) and g['cx']==by[k]['cx'] and
               g['rescans']==by[k]['reached_target'],'guard accounting')
        by[k]['guard'] = g
    metrics = table(root,'forward_loads')
    ref = {(r['block'],r['loads'],r['load']):r for r in metrics if r['policy']=='float'}
    for k in by:
        rows = [r for r in metrics if r['policy']==k]
        verify(len(rows)==2*len(ref),'load metrics')
        for scope in ('all','per_load'):
            chosen = [r for r in rows if (r['load']=='all')==(scope=='all')]
            delta = total(chosen,'changed predictions')
            for field in ('state_accuracy','fs_f1','f1','disagg','mae_A'):
                diffs = []
                for r in chosen:
                    baseline = ref[r['block'],r['loads'],r['load']]
                    if r[field] and baseline[field]:
                        diffs.append(float(r[field])-float(baseline[field]))
                delta[field] = dict(min=min(diffs),max=max(diffs),defined=len(diffs))
            by[k][scope] = delta
    ratios = []
    for (block,loads,seed),rr in sorted(multi.items()):
        cost = {r['policy']:int(r['cx']) for r in rr}
        ratios.append(dict(block=block,loads=loads,seed=seed,
                           saving=1-cost['adaptive2']/cost['fixed21']))
    return dict(policies=by,savings=ratios)


def hardware(root):
    folder = root/'hardware'
    m = json.loads((folder/'run.json').read_text())
    verify(sha((folder/'plan.md').read_bytes())==m['plan'],'pilot plan')
    rows = table(folder,'counts')
    verify(sorted(int(r['index']) for r in rows)==list(range(12)),'experiment order')
    outcome = {}
    for row in rows:
        x,f,mode = int(row['case']),int(row['f']),row['mode']
        y,probe = {39:(42,0),43:(41,3)}[x]
        verify(int(row['probe'])==probe,'probe')
        circuit = root/'fez'/f'{x}_{y}_{f}_{mode}.qasm'
        verify(sha(circuit.read_bytes())==row['logical_hash'],'logical circuit')
        qasm = (folder/f"routed_{int(row['index']):02}.qasm").read_text()
        verify(qasm.count('\ncz ')==int(row['cz']) and qasm.count('\nmeasure ')==2,'routed program')
        counts = [int(row[f'n{i:02b}']) for i in range(4)]
        n = sum(counts)
        verify(n==m['shots']==2048 and min(counts)>=0,'shot counts')
        p = counts[probe]/n
        z = 1.95996398454
        center = (n*p+z*z/2)/(n+z*z)
        half = z*math.sqrt(n*p*(1-p)+z*z/4)/(n+z*z)
        for k,v in zip(('p','lower','upper'),(p,center-half,center+half)):
            verify(math.isclose(float(row[k]),v,abs_tol=1e-12),'probability')
        outcome[x,f,mode] = p
    verify(set(outcome)=={(x,f,m) for x in (39,43) for f in (2,4)
                           for m in ('uniform','point','specialized')},'missing control')
    return dict(shots=12*m['shots'],difference={x:outcome[x,2,'specialized']-
                outcome[x,4,'specialized'] for x in (39,43)})


def audit(root):
    result = {}
    for name in ('pairs','hybrid','robust_pairs','robust_hybrid','paths'):
        data = table(root,name)
        key = ('mode','policy') if name=='paths' else ('policy',)
        result[name] = {'/'.join(k):resources(rr) for k,rr in groups(data,*key).items()}
        if name.startswith('robust'):
            verify(all(len(rr)==40 for rr in groups(data,'policy').values()),name)
        if name in ('pairs','robust_pairs'):
            prefix = name.removesuffix('pairs')
            levels = groups(table(root,prefix+'levels'),'case','policy','seed')
            for r in data:
                s = total(levels[r['case'],r['policy'],r['seed']],'phases ends')
                verify(s['phases']==int(r['phases']) and s['ends']==int(r['runs']),'levels')
            verify(len(table(root,prefix+'misses'))==sum(int(r['address_misses']) for r in data),'misses')
    for key in ('forward','reserved'):
        sub = root if key=='forward' else root/key
        result[key] = forward(sub,key=='reserved')
    for category, subset in [('original',False),('forward',True)]:
        data = [r for r in table(root,'classical') if r['case'].startswith('block')==subset]
        result['cpu_'+category] = total(data,'pairs keys scan_scores cached_scores remaining_full_checks')
        for field in ('scan_ms','cached_ms'):
            result['cpu_'+category][field] = sum(float(r[field]) for r in data)
    gates = table(root,'gates')
    verify(len(gates)==13 and all(r['hit']=='1' for r in gates),'gate trajectories')
    if (root/'aer.json').exists():
        checks = json.loads((root/'aer.json').read_text())['cases']
        verify(len(checks)==8 and all(max(r['max_probability_error'],
               r['max_work_bit_probability_one'])<1e-8 for r in checks),'Aer')
    pilot = root if (root/'hardware').exists() else Path(__file__).resolve().parent/'pilot'
    result['hardware'] = hardware(pilot)
    return result


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('output'))
    root = ap.parse_args().out
    values = audit(root)
    (root/'summary.json').write_text(json.dumps(values,indent=2,sort_keys=True)+'\n')
    for k in ('forward','reserved'):
        policies = values[k]['policies']
        for p,r in policies.items():
            print(k,p,r['joint_changes'],r['search'],r['cx'],
                  round(100*(1-r['cx']/policies['fixed21']['cx']),3))
        print('Safeguard',policies['adaptive2']['guard'])
    print('Checks passed. See',root/'summary.json')
