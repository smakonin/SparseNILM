"""Build the offline report for the audited Stage 8 sweep."""
import argparse
import json
from pathlib import Path
from codec8 import HERE
from experiment import records


def render(folder):
    summary = records(folder/'summary.csv')
    checks = json.loads((folder/'verified.json').read_text())
    block = records(folder/'block_accuracy.csv')
    pairs = records(folder/'appliances.csv')
    if (checks['supported'],checks['comparisons'],checks['paths_choice'],
            checks['original_choice'],checks['trajectory_misses'],checks['search_misses']) != (
            44291,310163,16,21,0,0):
        raise ValueError('Review interpretation for these results')
    for f,changed,path in [(8,58,28),(12,1,3),(16,2,0),(18,8,1),(21,0,0),(24,8,0)]:
        item = summary[f]
        if (int(item['pairs_vs_float']),int(item['paths_vs_24']))!=(changed,path):
            raise ValueError(f)
    def ratios(rows):
        data = {}
        for r in rows:
            data.setdefault(r['case'],{}).setdefault(r['f'],[]).append(
                [r['load']]+[float(r[k]) if r[k] else None for k in ('disagg','fs_f1','mae_A')])
        return data
    payload = dict(summary=summary,pair=ratios(pairs),path=ratios(block))
    html = (HERE/'precision.html').read_text(encoding='utf-8')
    html = html.replace('/*RESULTS*/null',json.dumps(payload,separators=(',',':')))
    (folder/'report.html').write_text(html,encoding='utf-8')


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('output'))
    render(ap.parse_args().out)
