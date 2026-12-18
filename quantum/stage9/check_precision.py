"""Reproduce the precision regression check in Table 15 from Online Resource 1.

python3 check_precision.py /path/to/ESM_1.zip > decisions.csv

This read-only, standard-library check consumes the two stored calibration
curves. It does not rerun a quantum circuit or the coefficient solver.
The reference in each workload is fixed 21 with integer factor 20.
"""
import argparse
import csv
import hashlib
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from zipfile import ZipFile

ROOT = 'quantum/stage9/evidence/'
GROUPS = ['four', 'ampds52', 'r1hz', 'original', 'blocks', 'reserved']
POLICIES = {'fixed21', 'adaptive2', 'adaptive4', 'jump2', 'hold2reset',
            'hold2', 'hold3', 'hold4', 'hold5', 'hold6', 'hold7', 'hold8', 'hold12'}

def read_curves(archive):
    curves = defaultdict(dict)
    hashes = {name: digest for digest, name in
              (line.split(None, 1) for line in archive.read('SHA256SUMS').decode().splitlines())}
    for path in ('matched4_curve.csv', 'large/calibration.csv'):
        raw = archive.read(ROOT + path)
        if hashlib.sha256(raw).hexdigest() != hashes[ROOT + path]:
            raise ValueError('Checksum mismatch in ' + path)
        for row in csv.DictReader(raw.decode().splitlines()):
            g = row.get('group', 'four')
            f = int(row['factor'])
            k = g, row['policy']
            if f in curves[k]:
                raise ValueError(('Duplicate factor', k, f))
            # Use the supplied exact fractions for the four-entry data. For
            # large lists preserve the digits printed by the numerical solver.
            prefix = 'exact_' if g == 'four' else ''
            a, s = (Fraction(row[prefix + x]) for x in ('address', 'joint'))
            curves[k][f] = a, s, int(row.get('meets_both',row.get('feasible')))
    if set(curves) != {(g,p) for g in GROUPS for p in POLICIES}:
        raise ValueError('Different workloads or policies')
    return curves

def decisions(curves):
    for g in GROUPS:
        a0,s0,_ = curves[g, 'fixed21'][20]
        if min(a0,s0) <= 0:
            raise ValueError('Nonpositive baseline')
        for p in sorted(POLICIES):
            c = curves[g,p]
            address = state = both = None
            # A single limit is weaker than the conjunction. The archived
            # prefix through the first joint pass (or 80) therefore suffices.
            for f in range(1,81):
                a,s,m = c[f]
                if m != int(a<=a0 and s<=s0):
                    raise ValueError(('Stored acceptance disagrees',g,p,f))
                if a<=a0 and address is None:
                    address = f
                if s<=s0 and state is None:
                    state = f
                if a<=a0 and s<=s0:
                    both = f
                    break
            if address is not None:
                a,s,_ = c[address]
                relative = [format(100*float(v),'.6f') for v in (a/a0,s/s0)]
                absolute = [format(float(v),'.16g') for v in (a,s)]
            else:
                relative,absolute = ['',''],['','']
            yield [g,p,address,state,both,int(address!=both),*relative,*absolute,
                   format(float(a0),'.16g'),format(float(s0),'.16g')]

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('archive', type=Path)
    args = ap.parse_args()
    with ZipFile(args.archive) as z:
        results = list(decisions(read_curves(z)))
    writer = csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow('workload policy F_address F_state F_both address_only_changes_choice address_pct state_pct address_at_Fa state_at_Fa address_limit state_limit'.split())
    writer.writerows(results)
    print(len(results),'policy and workload combinations,',
          sum(r[5] for r in results),'different with the address test alone,',
          sum(r[3]!=r[4] for r in results),'different with the state test alone.',
          file=sys.stderr)
