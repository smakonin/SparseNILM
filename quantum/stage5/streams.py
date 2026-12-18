"""Recover the ordered AMPds streams from SparseNILM's original CSV."""
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
INPUT = HERE.parent / 'inputs'
INFO = json.loads((INPUT/'manifest.json').read_text())
CASES = INFO['cases']
LENGTHS = (2, 4, 8, 16, 32, 64, 128)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def stream(case):
    name = case.split('_')[0]
    raw = gzip.decompress((HERE / (name+'.txt.gz')).read_bytes())
    expected = json.loads((HERE/'streams.json').read_text())
    if digest(raw) != expected[name]:
        raise ValueError('Ordered stream changed')
    data = tuple(map(int, raw.split()))
    with (INPUT/(name+'.csv')).open() as f:
        pairs = [tuple(map(int,r.values())) for r in csv.DictReader(f)]
    if list(Counter(zip(data, data[1:])).items()) != [((x,y),k) for x,y,k in pairs]:
        raise ValueError('Ordering or frequencies disagree with Stage 2')
    return data


if __name__ == '__main__':
    path = HERE.parents[1]/'datasets/AMPdsR1_1min_A.csv'
    if digest(path.read_bytes()) != INFO['original_sha256'][path.name]:
        raise ValueError('Input recording changed')
    with path.open() as f:
        series = [int(float(row['WHE'])*10) for row in csv.DictReader(f)]
    checks = {}
    for name, values in [('week',series[-10081:]), ('paper',series[:52001])]:
        raw = ('\n'.join(map(str,values))+'\n').encode()
        checks[name] = digest(raw)
        (HERE/(name+'.txt.gz')).write_bytes(gzip.compress(raw,mtime=0))
    (HERE/'streams.json').write_text(json.dumps(checks,indent=2)+'\n')
    for name in checks:
        print(name, len(stream(name)), stream(name)[:16])
