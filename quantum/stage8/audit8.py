"""Cross-check the precision sweep and emit the operating points."""
import argparse
import json
from pathlib import Path

from codec8 import CASES, BITS, PRECISIONS, INITIAL, save
from experiment import records
from searches8 import LEVELS


def require(flag,context):
    if not flag:
        raise ValueError(context)


def total(rows,k):
    return sum(int(r[k]) for r in rows)


def index(rows,*keys):
    data = {tuple(r[k] for k in keys):r for r in rows}
    require(len(data)==len(rows),('Duplicate',keys))
    return data


def changes(rows,ref,key):
    return max(abs(float(r[key])-float(ref[r['case'],r['load']][key]))*100
               for r in rows if r[key] and r['load']!='all')


def audit(folder,stage7=None):
    def read(name):
        return records(folder/(name+'.csv'))
    pairs,blocks,paths = map(read,('pairs','blocks','paths'))
    loads,bl = map(read,('appliances','block_accuracy'))
    search = read('searches')
    require(len(index(pairs,'case','f'))==len(index(blocks,'case','f'))==260,'Cases')
    require(len(index(loads,'case','f','load'))==len(index(bl,'case','f','load'))==2912,'Loads')
    require(len(index(paths,'case','start','f'))==8250,'Sampled windows')
    require(len(index(search,'case','x','y','f'))==12*len(LEVELS),'Searches')
    lookup = index(loads,'case','f','load')
    for r in pairs:
        c,f = r['case'],r['f']
        require(int(r['pairs'])==CASES[c]['pairs']==sum(int(r[k]) for k in
            ('searchable','unsupported','singletons')),r)
        require(all(r[k]==v for k,v in lookup[c,f,'all'].items()),(c,f))
        if f!='float':
            require(int(r['float_refine_changes'])==0,r)
            require(int(r['joint_changes'])<=int(r['edge_changes']),r)
            require(int(r['joint_changes'])<=int(r['changed']),r)
    for r in blocks:
        require(int(r['scored'])==int(r['supported'])*7,r)
        require(total([r],'supported')+int(r['unsupported'])==int(r['windows']),r)
    def at(rows,f):
        return [r for r in rows if r['f']==str(f)]
    ref = index(at(loads,'float'),'case','load')
    fixed = index(at(bl,24),'case','load')
    base = at(pairs,BITS)
    old = at(paths,BITS)
    comparisons = 0
    if stage7:
        previous = index(records(stage7),'case','start','layout')
        for r in old:
            for layout in ('packed','row'):
                src = previous[r['case'],r['start'],layout]
                for k,j in [('step','step'),('n','n'),('destination_index','destination_index'),
                            (layout+'_phase','first_phase_cx'),(layout+'_read','read_cx'),
                            (layout+'_qubits','qubits')]:
                    require(r[k]==src[j],(k,r,src))
                comparisons += 1
    table = []
    for f in PRECISIONS:
        p,w,h = at(pairs,f),at(blocks,f),at(paths,f)
        paper = [r for r in p if r['case'].startswith('paper')]
        week = [r for r in p if r['case'].startswith('week')]
        require(len(p)==len(w)==10 and len(h)==330,f)
        item = dict(f=f,initial=int(f in INITIAL),
                    paper_vs_float=total(paper,'vs_float'),week_vs_float=total(week,'vs_float'),
                    paper_vs_24=total(paper,'joint_changes'),week_vs_24=total(week,'joint_changes'),
                    pairs_vs_float=total(p,'vs_float'),pairs_vs_24=total(p,'joint_changes'),
                    load_changes_vs_24=total(p,'changed'),
                    pair_cx=total(p,'first_cx'),pair_saving=1-total(p,'first_cx')/total(base,'first_cx'),
                    peak_qubits=max(int(r['peak_qubits']) for r in p),
                    max_load_disagg_pp_vs_float=changes(at(loads,f),ref,'disagg'),
                    max_load_fs_f1_pp_vs_float=changes(at(loads,f),ref,'fs_f1'),
                    host_screen_words=total(p,'live_words'),fixed_recheck_pairs=total(p,'ambiguous'),
                    fixed_recheck_words=total(p,'rescore_words'),
                    float_recheck_pairs=total(p,'float_ambiguous'),
                    float_recheck_words=total(p,'float_rescore_words'),
                    sample_paths_vs_24=total(h,'path_change'),
                    intermediate_changes=total(h,'interior_changes'),
                    row_cx=total(h,'row_phase'),row_saving=1-total(h,'row_phase')/total(old,'row_phase'),
                    row_peak=max(int(r['row_qubits']) for r in h),
                    paths_vs_24=total(w,'path_changes'),endpoints_vs_24=total(w,'endpoint_changes'),
                    paths_vs_log_float=total(w,'vs_float_paths'),path_predictions_vs_24=total(w,'joint_changes'),
                    max_block_disagg_pp_vs_24=changes(at(bl,f),fixed,'disagg'),
                    max_block_fs_f1_pp_vs_24=changes(at(bl,f),fixed,'fs_f1'))
        table.append(item)
    save(folder/'summary.csv',table)
    def lowest(key,pool):
        return min(r['f'] for r in pool if r[key]==0)
    main = [r for r in table if r['initial']]
    trials = total(search,'trials')
    info = dict(pairs=total(base,'pairs'),unsupported=total(base,'unsupported'),
                singletons=total(base,'singletons'),comparisons=total(base,'searchable'),
                predictions=total(base,'predictions'),sampled_intermediate=total(old,'interior'),
                windows=total(at(blocks,BITS),'windows'),supported=total(at(blocks,BITS),'supported'),
                initial_paper_choice=lowest('paper_vs_24',main),
                extended_paper_choice=lowest('paper_vs_24',table),
                original_choice=lowest('paper_vs_float',table),
                paths_choice=lowest('paths_vs_24',table),
                stage7_checks=comparisons,gate_spot_checks=total(read('spot_checks'),'checked'),
                search_trials=trials,search_misses=total(search,'misses'),
                gate_trajectories=len(search),trajectory_misses=total(search,'sample_miss'))
    for key,target in [('initial_paper_choice','week_vs_24'),('extended_paper_choice','week_vs_24'),
                       ('original_choice','week_vs_float')]:
        info[key+'_week_changes']=table[info[key]][target]
    if (folder/'aer.json').exists():
        cases = json.loads((folder/'aer.json').read_text())['cases']
        info['aer_cases'] = len(cases)
        for field in ('max_probability_error','max_work_bit_probability_one'):
            info[field] = max(r[field] for r in cases)
            require(info[field]<=1e-8,field)
    if (folder/'original_metrics.csv').exists():
        validation = read('original_metrics')
        require(len(validation)==len(ref),'Missing reference metrics')
        for row in validation:
            right = ref[row['case'],row['load']]
            for key in ('actual_dA','absolute_error_dA'):
                require(float(row[key])==float(right[key]),row)
        info['original_checks']=len(validation)
    (folder/'verified.json').write_text(json.dumps(info,indent=2)+'\n')
    return info


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('output'))
    ap.add_argument('--stage7',type=Path)
    args = ap.parse_args()
    print(json.dumps(audit(args.out,args.stage7),indent=2))
