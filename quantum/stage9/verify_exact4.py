"""Check the rank recurrence against forward amplitude propagation on every list."""
from collections import defaultdict
from fractions import Fraction as Q
from pathlib import Path
import argparse
import csv

from exact4 import CASES, METHODS, read_case, candidates, compress
from test_exact4 import forward


def verify(root):
    with (root/'exact4_lists.csv').open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    by_key = {(r['case'],int(r['previous']),int(r['current']),r['policy'],int(r['factor'])):r for r in rows}
    if len(rows)!=len(by_key):
        raise ArithmeticError('Duplicate input')
    totals = defaultdict(lambda: [0,0,Q(0),Q(0)])
    keys = 0
    for case in sorted(CASES):
        model,pairs,_,_ = read_case(case)
        for x,y,freq in pairs:
            a,b,dst,_ = candidates(model,x,y)
            if len(a)!=4:
                continue
            keys += 1
            a,b = compress(a,21),compress(b,21)
            order = sorted(range(4),key=lambda i:(a[i]+b[i],i))
            for name,(levels,promote) in METHODS.items():
                for factor in (16,20):
                    row = by_key.pop((case,x,y,name,factor))
                    law = forward(a,b,levels,promote,2*factor)
                    addr = sum(law[1:])
                    joint = sum((law[j] for j,i in enumerate(order)
                                 if dst[i]!=dst[order[0]]),Q(0))
                    if (sum(law)!=1 or addr!=Q(row['exact_address']) or joint!=Q(row['exact_joint'])
                            or int(row['frequency'])!=freq or float(row['p_joint'])!=float(joint)
                            or float(row['p_address'])!=float(addr)):
                        raise ArithmeticError((case,x,y,name,factor))
                    for scope in ('all',case):
                        z = totals[scope,name,factor]
                        z[0] += 1
                        z[1] += freq
                        z[2] += addr*freq
                        z[3] += joint*freq
    with (root/'exact4.csv').open(newline='') as handle:
        for row in csv.DictReader(handle):
            calc = totals.pop((row['case'],row['policy'],int(row['factor'])))
            if (calc!=[int(row['lists']),int(row['calls']),Q(row['exact_address']),Q(row['exact_joint'])]
                    or float(row['expected_address_misses'])!=float(calc[2])
                    or float(row['expected_joint_changes'])!=float(calc[3])):
                raise ArithmeticError('Bad total')
    if by_key or totals or not keys:
        raise ArithmeticError('Incomplete census')
    print('Verified',keys,'lists and',len(rows),'policy and budget combinations.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('output'))
    verify(parser.parse_args().out)
