"""Summarize matched periods for the two homes without averaging percentages."""
from collections import Counter
from pathlib import Path
import argparse
import numpy as np

from ambiguity9 import read
from forward9 import save,SEEDS,SCHEDULES
from r1hz_minutes import COUNTS
from scaling9 import projection


def summarize(folder):
    manifest=read(folder/'forward_manifest.csv')
    home=int(manifest[0]['block'])==4
    scales=read(folder/'scaling.csv')
    candidates=read(folder/'sizes.csv')
    sims=read(folder/'forward.csv')
    costs=read(folder/'forward_loads.csv')
    scores=read(folder/'ambiguity.csv')
    changes=read(folder/'timing_of_first_promotion.csv')
    choices=[('matched',COUNTS)]
    if not home:
        choices.append(('original_counts',(2,5,10,15,19)))
    choices.extend((f'n{v}',(v,)) for v in (COUNTS if home else (*COUNTS,19)))
    for name,ns in choices:
        for block in (['all'] if home else ['all','0','1','2','3']):
            def keep(r):
                return (block=='all' or r['block']==block) and int(r['loads']) in ns
            subset=[r for r in scales if keep(r)]
            cases={r['case'] for r in subset}
            rows=[r for r in sims if keep(r)]
            picks=[r for r in changes if r['case'] in cases]
            bins=Counter()
            cached=Counter()
            for r in candidates:
                if r['case'] in cases:
                    bins[int(r['n'])]+=int(r['count'])
                    cached[int(r['n'])]+=int(r['distinct'])
            total=lambda rr,col:sum(int(r[col]) for r in rr)
            pool=lambda rr,col:sum(float(r[col]) for r in rr)
            def policy(p):
                return [r for r in rows if r['policy']==p]
            def cost(p):
                return total(policy(p),'cx')
            adaptive=policy('adaptive2')
            hits=total(adaptive,'runs')
            if len(rows)!=len(cases)*len(SEEDS)*len(SCHEDULES) or hits!=total(picks,'runs'):
                raise ArithmeticError('Cohort size')
            count=sum(bins.values())
            q=projection(bins)
            if q['eligible']*len(SEEDS)!=total(picks,'eligible'):
                raise ArithmeticError('Eligible runs')
            closest=[r for r in scores if r['case'] in cases and r['f']=='2' and r['padded']=='all']
            calls=total(closest,'calls')
            if calls*len(SEEDS)!=hits:
                raise ArithmeticError('Uncapped vs finite denominator')
            row=dict(group=name,block=block,models=len(cases),
                     states=subset[0]['states'] if len(cases)==1 else '',
                     decisions=count,unsupported=bins[0],single=bins[1],calls=calls,
                     mean=q['scan']/count,median=float(np.median(np.repeat(list(bins),list(bins.values())))),
                     maximum=max(bins),eligible=q['eligible'],scan=q['scan'],query_pct=q['saved_pct'],
                     cached_pct=projection(cached)['saved_pct'],twice_pct=projection(bins,2)['saved_pct'],
                     cached_twice_pct=projection(cached,2)['saved_pct'],
                     close_pct=100*total(closest,'close')/calls,
                     marked_pct=100*total(closest,'marks_at_best')/calls,
                     ties=total(closest,'same_integer'),
                     predicted_early=100*pool(closest,'before')/calls,
                     predicted_late=100*pool(closest,'after')/calls,
                     early=total(picks,'before'),late=total(picks,'after'),
                     outside=total(picks,'outside'),early_outside=total(picks,'before_outside'),
                     eligible_early=total(picks,'eligible_before'),
                     runs=hits,early_pct=100*total(picks,'before')/hits,
                     late_pct=100*total(picks,'after')/hits,
                     cx_fixed=cost('fixed21'),cx_hold=cost('hold7'),cx_adaptive=cost('adaptive2'),
                     saved_fixed=100*(1-cost('adaptive2')/cost('fixed21')),
                     saved_hold=100*(1-cost('adaptive2')/cost('hold7')),
                     reads_fixed=total(policy('fixed21'),'fine_reads'),
                     reads_adaptive=total(adaptive,'fine_reads'),
                     read_cx=total(adaptive,'read_cx'),
                     hold_search=total(policy('hold7'),'search'),
                     address=total(adaptive,'address_misses'),encoding=total(adaptive,'encoding'),
                     search=total(adaptive,'search'),joint=total(adaptive,'joint_changes'))
            for p in ('float','fixed21','adaptive2','hold7'):
                selected=[r for r in costs if keep(r) and r['policy']==p and r['load']=='all']
                err=total(selected,'absolute_error_dA')
                row[p+'_accuracy']=1-err/(2*total(selected,'actual_dA'))
                row[p+'_mae']=err/(10*total(selected,'predictions'))
            yield row


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--inputs',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    results=list(summarize(args.inputs))
    args.out.mkdir(parents=True,exist_ok=True)
    save(args.out/'summary.csv',results)
    for r in results:
        if r['group']=='matched':
            print('Block',r['block'],'models',r['models'],'adaptive saving over fixed and hold7',
                  round(r['saved_fixed'],3),round(r['saved_hold'],3),
                  'encoding and search changes',r['encoding'],r['search'])
