"""Paired simulations. The search observes measured addresses and their scores only."""
from dataclasses import dataclass
import math

import numpy as np

from oracle9 import cap, ladder_cx, marked_probability


def packed(a,b,n):
    """Vector Stage 8 packed cost, allowing a different live length in each row."""
    size = a.shape[1]
    valid = np.arange(size)<n[:,None]
    # A long survivor can exceed 31 bits. Use the unused integer range
    # of the narrower link for packing, without dropping any score bits.
    w1,w2 = int(a.max()).bit_length(),int(b.max()).bit_length()
    if np.any(a<0) or np.any(b<0) or w1+w2>62 or max(w1,w2)>32:
        raise ValueError('Packed count needs nonnegative words fitting the supported range')
    both = np.where(valid,a|(b<<w1)|(1<<62),0)
    either = both
    read = np.zeros(len(n),np.int64)
    while both.shape[1]>1:
        lo,hi = both[:,::2],both[:,1::2]
        common = lo&hi
        read += np.bitwise_count(lo^hi).sum(axis=1,dtype=np.int64)
        lo,hi = either[:,::2],either[:,1::2]
        either = lo|hi
        if common.shape[1]>1:
            read += 12*(either!=common).sum(axis=1)
            read += 2*((lo!=common)&(hi!=common)).sum(axis=1)
        both = common
    w = np.frexp(np.where(valid,a,0).max(axis=1)+np.where(valid,b,0).max(axis=1))[1]
    return 2*read,w.astype(np.int64).clip(min=1)


@dataclass
class Level:
    f: int
    order: np.ndarray
    rank: np.ndarray
    count: np.ndarray
    read: np.ndarray
    widths: np.ndarray


class Bank:
    """Host-only order statistics, analogous to Stage 2's analytic simulator.

    All rows have identical padded width. No precomputed ranks, counts, or
    flags cross into the classical controller. No shortlist is prepared.
    """
    def __init__(self,a,b,n,target,levels):
        a,b,n = (np.asarray(x,np.int64) for x in (a,b,n))
        d = a.shape[1]
        if (a.shape!=b.shape or len(n)!=len(a) or d<2 or d&(d-1)
                or np.any(n<=d//2) or np.any(n>d)):
            raise ValueError('Use live lengths with the same padded width')
        self.d,self.q,self.n,self.target = d,d.bit_length()-1,n,target
        self.a,self.b = a,b
        self.full = a+b
        self.levels = {}
        valid = np.arange(d)<n[:,None]
        for f in sorted(set(levels)|{target}):
            if not 0<=f<=target:
                raise ValueError(f)
            s = target-f
            x,y = a>>s,b>>s
            read,w = packed(x,y,n)
            values = np.where(valid,x+y,1<<33)
            order = np.argsort(values,axis=1,kind='stable').astype(np.int32)
            rank = np.empty_like(order)
            np.put_along_axis(rank,order,np.arange(d,dtype=np.int32)[None,:],axis=1)
            if s:
                # Count the sorted prefix at or below the measured bound, then
                # subtract the incumbent. Offsets separate rows of the batch.
                offsets = (np.arange(len(n),dtype=np.int64)<<34)[:,None]
                ordered = np.take_along_axis(values,order,axis=1)+offsets
                limit = (self.full>>s)+offsets
                right = np.searchsorted(ordered.ravel(),limit,side='right')
                count = right-np.arange(len(n))[:,None]*d-1
            else:
                count = rank
            self.levels[f] = Level(f,order,rank,np.where(valid,count,n[:,None]).astype(np.int32),read,w)

    def price(self,f,row,old):
        """Per-phase CX counts, excluding diffusion."""
        lev = self.levels[f]
        w = lev.widths[row]
        valid = old<self.n[row]
        value = self.full[row,old]
        if f==self.target:
            key = (value<<self.q)|old
            length = w+self.q
            extra = 0
        else:
            key = (value>>(self.target-f))+1
            length = w
            extra = ladder_cx(self.q)
        low = np.frexp(key & -key)[1]-1
        comp = np.where((key==0)|(key>=(1<<length)),0,3+12*(length-1-low))
        return lev.read[row]+32*w+np.where(valid,comp+extra,0)

    def sample(self,f,row,old,steps,u,v):
        lev = self.levels[f]
        count = lev.count[row,old]
        good = u<marked_probability(count,self.d,steps)
        pos = (v*np.where(good,count,self.d-count)).astype(np.int32)
        if f==self.target:
            rank = np.where(good,pos,count+pos)
        else:
            # Valid incumbent sits inside the coarse prefix and is explicitly
            # removed. Its address is the last member of the unmarked set.
            live = old<self.n[row]
            before = lev.rank[row,old]
            pos_marked = pos+((pos>=before)&live)
            pos_other = count+live+pos
            rank = np.where(good,pos_marked,np.where(pos_other==self.d,before,pos_other))
        return lev.order[row,rank]


def simulate(bank,schedule,rows,seed,factor=16,*,escalate=True,restart_on_conflict=None,
             observe_conflicts=None):
    """One complete search for each row ID. Repeated IDs get independent draws."""
    if tuple(sorted(set(schedule)))!=schedule or schedule[-1]!=bank.target:
        raise ValueError('Require increasing precision ending at the target')
    if restart_on_conflict is None:
        restart_on_conflict = escalate
    d = bank.d
    rng = np.random.default_rng(seed)
    size = len(rows)
    rows = np.asarray(rows,np.int64)
    n = bank.n[rows]
    old = rng.integers(d,size=size,dtype=np.int32)
    checks = np.ones(size,np.int32)
    fine = (old<n).astype(np.int32)
    growth = np.ones(size)
    steps = np.zeros(size,np.int32)
    level = np.zeros(size,np.int32)
    total = np.zeros(size,np.int32)
    used = np.zeros((len(schedule),size),np.int32)
    gate = np.zeros_like(used,dtype=np.int64)
    cap_limit = cap(d,factor)
    while True:
        active = total+checks+steps+1<=cap_limit
        if not active.any():
            break
        # Keep common random variates by round and trajectory across policies.
        u,v,t = rng.random((3,size))
        # Freeze levels before this round so escalations cannot act twice.
        before = level.copy()
        for k,f in enumerate(schedule):
            ix = np.flatnonzero(active&(before==k))
            if not len(ix):
                continue
            r,o,j = rows[ix],old[ix],steps[ix]
            draw = bank.sample(f,r,o,j,u[ix],v[ix])
            used[k,ix] += j
            gate[k,ix] += j*(bank.price(f,r,o)+ladder_cx(bank.q))
            total[ix] += j
            checks[ix] += 1
            # Only measured valid, distinct addresses need another full lookup.
            live = (draw<n[ix])&(draw!=o)
            fine[ix] += live
            # Gather just the measured values. Entries of padding are ignored.
            new,held = bank.full[r,draw],bank.full[r,o]
            improve = live & ((o>=n[ix])|(new<held)|((new==held)&(draw<o)))
            conflict = np.zeros(len(ix),bool)
            if f<bank.target:
                # Recover the measured coarse sum from the two separately
                # truncated factors, without using the marked count or rank.
                shift = bank.target-f
                low = (bank.a[r,draw]>>shift)+(bank.b[r,draw]>>shift)
                conflict = live & ~improve & (low<=(held>>shift))
                if observe_conflicts is not None and k==0 and conflict.any():
                    # Read-only diagnostics. Do not supply a rank, mark count or optimum
                    # to the controller. Integer array indexing returns separate copies.
                    observe_conflicts(ix[conflict],o[conflict])
                if escalate:
                    level[ix] += conflict
                if not restart_on_conflict:
                    conflict[:] = False
            old[ix] = np.where(improve,draw,o)
            m = np.where(improve|conflict,1.,np.minimum(math.sqrt(d),1.2*growth[ix]))
            growth[ix] = m
            steps[ix] = (t[ix]*np.ceil(m)).astype(np.int32)
    fallback = old>=n
    chosen = np.where(fallback,0,old)
    read = sum(used[k]*bank.levels[f].read[rows] for k,f in enumerate(schedule))
    return dict(chosen=chosen,phases=total,checks=checks+fallback,fine_reads=fine+fallback,
                fallback=fallback,raises=level,switched=level>0,final_precision=np.array(schedule)[level],
                target_phases=used[-1],cx=gate.sum(axis=0),read_cx=read,
                target_cx=gate[-1],diffusion_cx=total*ladder_cx(bank.q),
                **{f'phases_{f}':used[k] for k,f in enumerate(schedule)})
