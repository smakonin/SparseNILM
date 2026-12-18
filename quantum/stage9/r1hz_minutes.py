"""Read the recorded R1Hz currents and align exact elapsed-minute means."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

SOURCE_SHA = 'e7a4977130e2ad067f7e0e95f174b8736e3fcb215ac95d171e48f6efff4c0357'
START = 1505286000
TRAIN = 52*1440
TEST = 7*1440
ORDER = ('FRDG','CWSH','DWSH','BOIL','VACU','GEN1','DRYR','BEDP','GEN2',
         'GEN3','BEDA','KIT1','KIT2','GEN4','GEN5','OUTP','GEN6','CHRG')
COUNTS = (2,5,10,15,18)


def keep_marker(x):
    """Measured values are usable across a local clock change in Unix time."""
    if x in ('+','s'):
        return 0
    if x not in ('','t'):
        raise ValueError('Unrecognised current marker')
    return 1


def reduce_minutes(data,start):
    """Integer tenths of an ampere, averaging before rounding half up."""
    if data.ndim!=2 or data.shape[1]!=21 or len(data)%60:
        raise ValueError('Expected complete one-minute bins of 19 current channels')
    if not np.array_equal(data[:,0],np.arange(start,start+len(data))):
        raise ValueError('Timestamp gap or ordering change')
    good=data[:,1]==1
    sec=good.reshape(-1,60).sum(axis=1)
    if sec.min()<55:
        raise ValueError('Fewer than 55 measured seconds in a minute')
    amps=data[:,2:].copy()
    amps[~good]=0
    units=amps*10
    if (not np.isfinite(units).all() or np.any(units<0) or np.any(units>=2000) or
            np.any(np.abs(units-np.rint(units))>1e-7)):
        raise ValueError('Current range or resolution')
    sums=np.rint(units).astype(np.int64).reshape(-1,60,19).sum(axis=1)
    return (2*sums+sec[:,None])//(2*sec[:,None]),sec


def read_minutes(path):
    with path.open('rb') as h:
        if hashlib.file_digest(h,'sha256').hexdigest()!=SOURCE_SHA:
            raise ValueError('Expected the original R1Hz current.csv release')
    mins=[]
    counts=[]
    with path.open('rb') as h:
        header=h.readline().decode('ascii').strip().upper().split(',')
        if header[:5]!=['UNIX_TS','MARKER','DATE','TIME','MAIN'] or sorted(header[5:])!=sorted(ORDER):
            raise ValueError('Unexpected channel dictionary')
        use=[0,1,4]+[header.index(k) for k in ORDER]
        for day in range(59):
            v=np.loadtxt(h,delimiter=',',usecols=use,converters={1:keep_marker},
                         max_rows=86400,encoding='ascii')
            if len(v)!=86400:
                raise ValueError('Incomplete day')
            a,b=reduce_minutes(v,START+86400*day)
            mins.append(a)
            counts.append(b)
    return np.vstack(mins),np.concatenate(counts)


def prepare(path,out):
    data,sec=read_minutes(path)
    if data.shape!=(TRAIN+TEST,19):
        raise ValueError('Unexpected number of minutes')
    out.mkdir(parents=True,exist_ok=True)
    data=data.astype('<i8')
    np.save(out/'r1hz.npy',data,allow_pickle=False)
    meta=dict(source_sha256=SOURCE_SHA,file='current.csv',source_bytes=path.stat().st_size,
              start=START,split=START+TRAIN*60,end_exclusive=START+(TRAIN+TEST)*60,
              channel_order=['MAIN',*ORDER],minimum_complete_seconds=int(sec.min()),
              measured=int(sec.sum()),omitted=int(len(data)*60-sec.sum()),
              training_omitted=int(TRAIN*60-sec[:TRAIN].sum()),
              test_omitted=int(TEST*60-sec[TRAIN:].sum()),
              complete_seconds_by_affected_minute={str(i):int(sec[i]) for i in np.flatnonzero(sec!=60)},
              sha256_le_i64=hashlib.sha256(data.tobytes()).hexdigest())
    (out/'provenance.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps(meta,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('current_csv',type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    prepare(args.current_csv,args.out)
