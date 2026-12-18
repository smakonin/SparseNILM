"""Cross-check the saved tables, optionally against Stage 6 cost.csv."""
import argparse
import csv
import json
from pathlib import Path

from layouts import LAYOUTS, save
from benchmark import SIZES, TRIALS
from streams import CASES


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def by_key(rows,fields):
    result = {}
    for row in rows:
        key = tuple(row[k] for k in fields)
        if key in result:
            raise ValueError(f'Duplicate {key}')
        result[key] = row
    return result


def require(value,context):
    if not value:
        raise ValueError(context)


def verify(root,stage6=None):
    c = read(root/'coverage.csv')
    require(sorted(r['case'] for r in c)==sorted(CASES),'Incomplete coverage')
    for r in c:
        require(int(r['eligible'])==int(r['static_keys'])+int(r['repeats']),r)
    totals = {k:sum(int(r[k]) for r in c) for k in c[0] if k not in ('case','largest')}
    totals['largest'] = max(int(r['largest']) for r in c)
    w = by_key(read(root/'windows.csv'),('case','start','layout'))
    window_rows = []
    for name in LAYOUTS:
        paired = [(v,w[case,i,'packed']) for (case,i,m),v in w.items() if m==name]
        require(len(paired)==totals['supported'],name)
        for r,b in paired:
            require(all(r[k]==b[k] for k in ('step','destination_index','n')),r)
        summary = dict(layout=name,windows=len(paired),
                       peak_qubits=max(int(r['qubits']) for r,b in paired))
        for k in ('read_cx','first_phase_cx'):
            s = sum(int(r[k]) for r,b in paired)
            summary[k] = s
            summary[k+'_saving'] = 1-s/sum(int(b[k]) for r,b in paired)
        for tag,val in (('lower',-1),('equal',0),('higher',1)):
            diff = [int(r['first_phase_cx'])-int(b['first_phase_cx']) for r,b in paired]
            summary[tag] = sum(((d>0)-(d<0))==val for d in diff)
        window_rows.append(summary)
    require(len(w)==len(LAYOUTS)*totals['supported'],'Unexpected layout')
    save(root/'window_totals.csv',window_rows)
    expected = [('paper_15','60')]+[('balanced',str(n)) for n in SIZES]
    controls = [(s,str(n)) for s in ('independent','mixed') for n in (256,512,1024)]
    layouts = by_key(read(root/'layouts.csv'),('sample','n','layout'))
    require(len(layouts)==len(LAYOUTS)*len(expected+controls),'Incomplete comparison')
    trials = misses = failures = checked = 0
    best_rows = []
    for sample,n in expected+controls:
        base = layouts[sample,n,'packed']
        require(int(base['trials'])==TRIALS,base)
        trials += int(base['trials'])
        misses += int(base['misses'])
        for name in LAYOUTS:
            r = layouts[sample,n,name]
            for k in ('winner','sample_winner','sample_phases','sample_checks','misses',
                      'fallbacks','checks','phases','trials'):
                require(base[k]==r[k],(k,r))
            delta = int(r['read_cx'])-int(base['read_cx'])
            for field,count in (('sample_cx','sample_phases'),('mean_cx','phases')):
                require(float(r[field])==float(base[field])+delta*float(r[count]),r)
            failures += int(r['winner']!=r['sample_winner'])
        winner = min((layouts[sample,n,name] for name in LAYOUTS),key=lambda r:float(r['mean_cx']))
        best_rows.append(winner)
    save(root/'lowest_cx.csv',best_rows)
    if stage6 is not None:
        ref = by_key(read(stage6),('sample','n'))
        for key in expected:
            r = layouts[key+('packed',)]
            for k in ('width','switched','qubits','read_cx','first_phase_cx','depth',
                      'sample_cx','trials','misses','phases','checks','mean_cx','read_fraction'):
                require(float(r[k])==float(ref[key][k]),(key,k))
            checked += 1
    rows = by_key(read(root/'refresh.csv'),('sample','n','step','layout'))
    require(len(rows)==9*7*4,'Incomplete refresh')
    for (s,n,t,l),r in rows.items():
        if t=='4':
            for k,j in (('read_cx','read_cx'),('phase_cx','first_phase_cx'),('winner','winner')):
                require(r[k]==layouts[s,n,l][j],r)
    resident = by_key(read(root/'resident.csv'),('sample','n','step'))
    require(len(resident)==22,'Incomplete resident results')
    for (s,n,t),r in resident.items():
        if s=='paper_15':
            require(r['winner']==layouts[s,n,'packed']['winner'],r)
            continue
        refresh = rows[s,n,t,'packed']
        require(r['winner']==refresh['winner'],r)
        require(int(r['writes_x'])==int(refresh['link_flips'])+int(refresh['prefix_flips']),r)
    paths = read(root/'paths.csv')
    require(len(paths)==6,'Incomplete path controls')
    result = dict(coverage=totals,layouts=len(layouts),trials=trials,misses=misses,
                  trajectory_misses=failures,matched_stage6_rows=checked,
                  bitwise_reductions=sum(int(r['factor_checked']) for r in paths))
    if (root/'aer.json').exists():
        cases = json.loads((root/'aer.json').read_text())['cases']
        require(len(cases)==8,'Incomplete Aer checks')
        result['aer_cases'] = len(cases)
        for field in ('max_probability_error','max_work_bit_probability_one'):
            result[field] = max(r[field] for r in cases)
            require(result[field]<1e-8,field)
    (root/'checks.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('output'))
    ap.add_argument('--stage6',type=Path)
    args = ap.parse_args()
    print(json.dumps(verify(args.out,args.stage6),indent=2))
