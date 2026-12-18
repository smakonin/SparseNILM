"""Aggregate the structural census and sample estimates without pooling units."""
import argparse
import csv
import sys
from pathlib import Path

from streams import LENGTHS
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment import save


def read(folder, name):
    with (folder/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def total(rows,key):
    return sum(int(r[key]) for r in rows)


def summarize(folder):
    census = read(folder,'census')
    hybrid = read(folder,'hybrid')
    replay = read(folder,'simulation')
    rows = []
    for n in (*LENGTHS[1:],0):
        def select(records):
            return [r for r in records if int(r['length'])>2 and (not n or int(r['length'])==n)]
        c = select(census)
        h = select(hybrid)
        for factor in (1,2,4,8,16,32):
            r = [i for i in select(replay) if int(i['factor'])==factor]
            work = sum(int(i['edges'])*int(i['trials']) for i in r)
            rows.append(dict(length=n or 'all',factor=factor,trials=total(r,'trials'),
                             all_misses=total(r,'path_misses'),end_misses=total(r,'state_misses'),
                             all_ratio=(total(r,'phases')+total(r,'checks'))/work,
                             terminal_misses=total(r,'terminal_only_misses'),
                             terminal_ratio=total(r,'terminal_only_queries')/work,
                             switch_misses=total(r,'switched_misses'),
                             switch_ratio=total(r,'switched_queries')/work))
        work = sum(int(i['edges'])*int(i['trials']) for i in h)
        active = sum(int(i['switched'])*int(i['trials']) for i in h)
        yield dict(length=n or 'all',windows=total(c,'windows'),supported=total(c,'supported'),
                   path_changes=total(c,'path_differences'),state_changes=total(c,'state_differences'),
                   active_edges=total(c,'active_edges'),groups=total(c,'interior_groups'),
                   max_group=max(int(i['max_predecessors']) for i in c),
                   max_filtered=max(int(i['max_filtered']) for i in c),
                   sample=len(h)//2, switched=total(h,'switched')//2,
                   trials=total(h,'trials'),quantum_trials=active,hybrid_misses=total(h,'misses'),
                   savings_pct=100*(1-total(h,'query_proxy')/work),
                   mean_cx_active=total(h,'cx')/active,read_fraction=total(h,'read_cx')/total(h,'cx'))
    save(folder/'budgets.csv',rows)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('output'))
    args = ap.parse_args()
    results = list(summarize(args.out))
    save(args.out/'summary.csv',results)
    print(results[-1])
