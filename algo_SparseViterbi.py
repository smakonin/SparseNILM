#
# Alogirhtm/Module: the sparse Viterbi alorithm (algo_SparseViterbi.py)
# Copyright (C) 2013-2015 Stephen Makonin. All Right Reserved.
#

def _legacy_order(keys):
    """Emulate CPython 3.4 integer-key iteration for insert-only score tables.

    See Objects/dictobject.c in CPython v3.4.3 for growth and probing.
    Only used for ties in historical reproductions. State IDs are nonnegative.
    """
    slots = [None] * 8

    def insert(key):
        pos = perturb = hash(int(key))
        mask = len(slots) - 1
        while slots[pos & mask] is not None:
            pos = (5 * pos + perturb + 1) & mask
            perturb >>= 5
        slots[pos & mask] = key

    for used, key in enumerate(keys):
        if used >= (2 * len(slots) + 1) // 3:
            previous = slots
            minimum = 2 * used + len(previous) // 2
            slots = [None] * (1 << minimum.bit_length())
            for item in previous:
                if item is not None:
                    insert(item)
        insert(key)
    return (key for key in slots if key is not None)


def dict_argmax(d, legacy_ties=False):
    m_idx = m_val = 0
    
    tied = False
    for (idx, val) in d.items():
        if val > m_val:
            m_val = val
            m_idx = idx
            tied = False
        elif legacy_ties and val == m_val and val > 0:
            tied = True
    if tied:
        m_idx = next(idx for idx in _legacy_order(d) if d[idx] == m_val)

    return (m_val, m_idx)

def disagg_algo(hmm, y, *, legacy_ties=False):
    cdone = [0, 0]
    ctotal = [hmm.K, hmm.K * hmm.K]
    
    P0 = hmm.P0
    A = hmm.A
    B = hmm.B
    Pt = [{}, {}]
    
    for (j, p_b) in B[y[0]]:
        if P0[j] == 0:
            continue        
        Pt[0][j] = P0[j] * p_b
        cdone[0] += 1
    
    for (j, p_b) in B[y[1]]:
        for (i, p_a) in A[j]:
            if i not in Pt[0]:
                continue

            p = Pt[0][i] * p_a * p_b
            cdone[1] += 1
            if j not in Pt[1] or p >= Pt[1][j]:
                Pt[1][j] = p

    return dict_argmax(Pt[1], legacy_ties) + tuple([Pt[1]]) + (cdone, ctotal)
