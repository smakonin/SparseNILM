"""Positive control with independent binary Markov chains and noisy observations."""
import numpy as np

from layouts import fit, SEED
from trellis import SCALE, quantize, trace
from synthetic import OBS


def expand(origin, weights):
    values = np.array([origin],np.int64)
    for w in weights:
        values = np.r_[values,values+int(w)]
    return values


def weights(q):
    """Binary log-odds in eighths. Components intentionally have unequal strengths."""
    k = np.arange(q)
    return (3+7*k%13, 5+5*k%12, 2+3*k%9)


def factor_cost(coeff):
    """Joint normalized cost over all bit strings, with one rounding at the end."""
    exponent = expand(0,coeff)/8
    probability = np.exp2(-exponent)
    probability /= probability.sum()
    return probability


def flip(model, code):
    """Rewrite f(i XOR code) in the bits of i."""
    base,d = model
    result = []
    for k,w in enumerate(d):
        if code >> k & 1:
            base += w
            w = -w
        result.append(w)
    return base,tuple(result)


def minimum(left,right):
    """Minimum, then first address, in one comparison per independent bit."""
    cost = left[0]+right[0]
    address = 0
    for k,(a,b) in enumerate(zip(left[1],right[1],strict=True)):
        if a+b<0:
            cost += a+b
            address |= 1 << k
    return cost,address


def advance(prefix, link, obs):
    """Exact coefficient update without materializing a predecessor table.

    link[0] includes both normalizers. The destination emission penalty is
    applied after the per-bit minimization over predecessor states.
    """
    base = prefix[0]+link[0]
    delta = []
    for k,(a,t,e) in enumerate(zip(prefix[1],link[1],link[2],strict=True)):
        y = obs>>k & 1
        zero = min(0,a+t)+y*e
        one = min(t,a)+(1-y)*e
        base += zero
        delta.append(one-zero)
    return base,tuple(delta)


def path(n, mixed=False):
    """Seven exact updates. Yield destination-zero rows and full-layer audit data."""
    if n<2 or n&(n-1):
        raise ValueError('Expected power-of-two size')
    q = n.bit_length()-1
    a,t,e = weights(q)
    prior,trans,emit = map(factor_cost,(a,t,e))
    if mixed:
        prior = np.random.default_rng([SEED,7,n]).exponential(size=n)
        prior /= prior.sum()
    ids = np.arange(n)
    obs = tuple((v*73)%n for v in OBS)
    prefix = quantize(-np.log2(prior*emit[obs[0]^ids]))
    fixed = lambda v: tuple(int(w)*(SCALE//8) for w in v)
    link = int(quantize(-np.log2(trans[0]*emit[0]))),fixed(t),fixed(e)
    model = None if mixed else (int(quantize(-np.log2(prior[0]*emit[0]))),
                                 tuple(x+y for x,y in zip(fixed(a),fixed(e),strict=True)))
    history, audit, records = [],[],[]
    for step,y in enumerate(obs[1:],1):
        # Original address equals predecessor ID, including on ties.
        b = quantize(-np.log2(trans[ids^ids[:,None]]*emit[ids^y,None]))
        values = b + prefix
        winner = values.argmin(axis=1)
        current = values[ids,winner]
        history.append(winner)
        ties = int(np.sum((values==current[:,None]).sum(axis=1)>1))
        if model is not None:
            if fit(prefix)!=model:
                raise ArithmeticError('Prefix lost additivity')
            next_model = advance(model,link,y)
            np.testing.assert_array_equal(current,expand(*next_model))
            parents = []
            for j in range(n):
                base,d = flip(link[:2],j)
                base += sum(w for k,w in enumerate(link[2]) if (j^y)>>k & 1)
                score,source = minimum(model,(base,d))
                if source!=winner[j] or score!=current[j]:
                    raise ArithmeticError('Component update or tie mismatch')
                parents.append(source)
            audit.append(parents)
            model = next_model
        records.append((step,y,prefix,b[0].copy(),ties,int(winner[0])))
        prefix = current
    final = int(prefix.argmin())
    best = trace(None,history,final)
    if model is not None:
        score,end = minimum(model,(0,(0,)*q))
        if score!=prefix[final] or trace(None,audit,end)!=best:
            raise ArithmeticError('Component traceback mismatch')
    return records,best,int(prefix[final])
