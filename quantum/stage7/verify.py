"""Check both operand registers immediately before the Viterbi addition."""
import numpy as np

from layouts import problem
from gates import Circuit, basis, bits


def operands(p,c):
    stop = c.sections['edge_read']+c.sections['source_read']
    wires,sign = basis(Circuit(c.n,c.ops[:stop],c.registers))
    valid = bits(wires[c.registers['valid'][0]],p.size)
    if sign or not np.array_equal(valid,p.reference()[1]):
        raise ArithmeticError('Incorrect support or phase during read')
    for name,word in (('left',p.left[p.source]),('right',p.right)):
        actual = np.zeros(p.size,np.int64)
        for k,t in enumerate(c.registers[name]):
            actual |= bits(wires[t],p.size).astype(np.int64)<<k
        np.testing.assert_array_equal(actual[valid],word[valid[:len(word)]])
