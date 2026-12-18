"""Primitive reversible gates, bit-parallel simulation and optional Qiskit export.

Wires and integer words are little-endian. X, CX, CCX, Z and CZ are self inverse.
The only simulated phases here are signs. An arbitrary superposition on the
address register is covered by verifying each basis state and its relative sign.
"""
from collections import Counter
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Circuit:
    n: int = 0
    ops: list = field(default_factory=list)
    registers: dict = field(default_factory=dict)
    sections: dict = field(default_factory=dict)

    def alloc(self, name, width):
        if name in self.registers or width < 0:
            raise ValueError(name)
        wires = tuple(range(self.n, self.n + width))
        self.n += width
        self.registers[name] = wires
        return wires

    def gate(self, name, *wires):
        self.ops.append((name, *wires))

    def undo(self, start, stop=None):
        self.ops.extend(reversed(self.ops[start:stop]))

    def stats(self):
        counts = Counter()
        depth, cc_depth = [0] * self.n, [0] * self.n
        for op in self.ops:
            name, wires = op[0], op[1:]
            counts[name] += 1
            d = 1 + max(depth[i] for i in wires)
            t = int(name == 'ccx') + max(cc_depth[i] for i in wires)
            for i in wires:
                depth[i], cc_depth[i] = d, t
        return dict(qubits=self.n, depth=max(depth), ccx_depth=max(cc_depth),
                    **{k: counts[k] for k in ('x','cx','ccx','z','cz')},
                    cx_equivalent=counts['cx'] + counts['cz'] + 6*counts['ccx'])

    def as_qiskit(self):
        from qiskit import QuantumCircuit
        qc = QuantumCircuit(self.n)
        dispatch = {g: getattr(qc, g) for g in ('x', 'cx', 'ccx', 'z', 'cz')}
        for op in self.ops:
            dispatch[op[0]](*op[1:])
        return qc


def rom(c, address, data, table, tmp):
    """Reversible XOR read with a shared prefix tree and clean AND ancillas.

    Prefixes with entirely zero data generate no gates. Unused input codes
    map to zero. The address and all prefix ancillas are restored.
    """
    items = [(i, int(word)) for i, word in enumerate(table) if word]
    if len(table) > 1 << len(address) or any(not 0 <= w < 1 << len(data) for _, w in items):
        raise ValueError('ROM value or address would overflow')

    def visit(node, depth, parent):
        if not node:
            return
        if depth == len(address):
            word = node[0][1]
            while word:
                k = (word & -word).bit_length() - 1
                if parent is None:
                    c.gate('x', data[k])
                else:
                    c.gate('cx', parent, data[k])
                word &= word - 1
            return
        bit = len(address) - 1 - depth
        q = address[bit]
        branches = ([], [])
        for i, word in node:
            branches[(i >> bit) & 1].append((i, word))
        for one, child in enumerate(branches):
            if not child:
                continue
            if not one:
                c.gate('x', q)
            if parent is None:
                visit(child, depth+1, q)
            else:
                flag = tmp[depth-1]
                c.gate('ccx', parent, q, flag)
                visit(child, depth+1, flag)
                c.gate('ccx', parent, q, flag)
            if not one:
                c.gate('x', q)

    visit(items, 0, None)


def add(c, a, b, carry, high=None):
    """Cuccaro-style ripple carry. Restore a and the zero carry, add a into b."""
    if len(a) != len(b) or not a:
        raise ValueError('Adder operands must have equal positive widths')
    for i, (x, y) in enumerate(zip(a, b)):
        z = a[i-1] if i else carry
        c.gate('cx', x, y)
        c.gate('cx', x, z)
        c.gate('ccx', z, y, x)
    if high is not None:
        c.gate('cx', a[-1], high)
    for i in reversed(range(len(a))):
        x, y, z = a[i], b[i], a[i-1] if i else carry
        c.gate('ccx', z, y, x)
        c.gate('cx', x, z)
        c.gate('cx', z, y)


def multiply(c, a, b, product, tmp):
    """Unsigned shift-add into a clean full-width product. Clean each partial row."""
    if len(product) != len(a) + len(b):
        raise ValueError('Incorrect product width')
    row = tmp[:len(b)]
    for i, x in enumerate(a):
        start = len(c.ops)
        for y, t in zip(b, row):
            c.gate('ccx', x, y, t)
        stop = len(c.ops)
        # All higher bits are still zero when this row is added.
        add(c, row, product[i:i+len(b)], tmp[len(b)], product[i+len(b)])
        c.undo(start, stop)


def mark_less(c, bits, constant, valid, tmp):
    """Apply -1 iff valid and the little-endian key is below constant."""
    if constant < 0 or constant >= 1 << len(bits):
        raise ValueError('Threshold overflow')
    if not constant:
        return
    start = len(c.ops)
    # Borrow from the first nonzero bit of the classical subtrahend.
    low = (constant & -constant).bit_length() - 1
    flag = tmp[0]
    c.gate('x', flag)
    c.gate('cx', bits[low], flag)
    for i in range(low+1, len(bits)):
        x, nxt = bits[i], tmp[i-low]
        if (constant >> i) & 1:
            # outgoing borrow = not(x and not incoming)
            c.gate('x', flag)
            c.gate('ccx', x, flag, nxt)
            c.gate('x', flag)
            c.gate('x', nxt)
        else:
            # outgoing borrow = not x and incoming
            c.gate('x', x)
            c.gate('ccx', x, flag, nxt)
            c.gate('x', x)
        flag = nxt
    end = len(c.ops)
    c.gate('cz', valid, flag)
    c.undo(start, end)


def compile_oracle(p, incumbent=None, *, reader=rom, packed=False):
    """None builds the clean score XOR. Otherwise build a phase comparison.

    The incumbent is a measured address. Its classical word and validity
    are the only score information required to compile the comparator.
    Stage 4 can supply an alternate read circuit or pack the independent
    factor words at their original edge address. Neither changes scoring.
    """
    c = Circuit()
    addr = c.alloc('address', p.addr_bits)
    src = c.alloc('source', 0 if packed else max(1, (len(p.left)-1).bit_length()))
    valid = c.alloc('valid', 1)[0]
    log = p.spec.mode == 'log'
    a = c.alloc('left', p.work_bits if log else p.left_bits)
    b = c.alloc('right', p.work_bits if log else p.right_bits)
    result = b if log else c.alloc('product', p.work_bits)
    word = result[p.spec.guard:]
    if incumbent is None:
        output = c.alloc('output', len(word))
        flag = c.alloc('supported', 1)[0]
        cmp_size = 0
    else:
        threshold, supported = p.at(incumbent)
        cmp_size = len(addr) + len(word)
    tmp = c.alloc('scratch', max(1, len(addr)-1, len(src)-1, cmp_size,
                                 0 if log else len(b)+1))
    if packed:
        # Invalid addresses read a zero word. Never combine the two scores here.
        rows = [(int(p.left[s]) | (int(v) << len(a)) | (1 << (len(a) + len(b))))
                if p.present[s] else 0 for s, v in zip(p.source, p.right, strict=True)]
        reader(c, addr, a+b+(valid,), rows, tmp)
        c.sections.update(edge_read=len(c.ops), source_read=0)
    else:
        reader(c, addr, src+b, [int(s) | (int(v) << len(src))
                                for s, v in zip(p.source, p.right, strict=True)], tmp)
        c.sections['edge_read'] = len(c.ops)
        reader(c, src, a+(valid,), [int(v) | (int(ok) << len(a))
                                    for v, ok in zip(p.left, p.present, strict=True)], tmp)
        c.sections['source_read'] = len(c.ops) - c.sections['edge_read']
    arithmetic = len(c.ops)
    if log:
        add(c, a, b, tmp[0])
    else:
        multiply(c, a, b, result, tmp)
    stop = len(c.ops)
    c.sections['arithmetic'] = stop - arithmetic
    if incumbent is None:
        # The support flag distinguishes a valid zero log cost from invalid.
        for q, out in zip(word, output, strict=True):
            c.gate('ccx', valid, q, out)
        c.gate('cx', valid, flag)
    elif not supported:
        c.gate('z', valid)
    else:
        # Address is the least significant field, implementing tie order.
        if not log:
            threshold = ((1 << len(word)) - 1) ^ threshold
            for q in word:
                c.gate('x', q)
        mark_less(c, addr+word, (threshold << len(addr)) | int(incumbent), valid, tmp)
        if not log:
            for q in word:
                c.gate('x', q)
    c.sections['compare_or_copy'] = len(c.ops)-stop
    c.undo(0, stop)
    c.sections['uncompute'] = stop
    return c


def basis(c, address_bits=None):
    """Execute each primitive on all computational inputs using bit-sliced integers."""
    n = len(c.registers['address']) if address_bits is None else address_bits
    width = 1 << n
    full = (1 << width) - 1
    # 1010..., 1100..., 11110000... from high bit to low bit.
    wires = [full // ((1 << (1 << b)) + 1) << (1 << b) for b in range(n)]
    wires += [0] * (c.n - n)
    phase = 0
    for op in c.ops:
        name = op[0]
        if name == 'x':
            wires[op[1]] ^= full
        elif name == 'cx':
            wires[op[2]] ^= wires[op[1]]
        elif name == 'ccx':
            wires[op[3]] ^= wires[op[1]] & wires[op[2]]
        elif name == 'cz':
            phase ^= wires[op[1]] & wires[op[2]]
        elif name == 'z':
            phase ^= wires[op[1]]
        else:
            raise ValueError(name)
    return wires, phase


def bits(mask, size):
    return np.unpackbits(np.frombuffer(mask.to_bytes((size+7)//8, 'little'),
                                      dtype=np.uint8), bitorder='little')[:size].astype(bool)


def execute(c):
    """Require unchanged address and clean workspace for every address."""
    n = len(c.registers['address'])
    size = 1 << n
    wires, phase = basis(c)
    for k, reg in c.registers.items():
        if k not in ('address', 'output', 'supported') and any(wires[i] for i in reg):
            raise ArithmeticError(f'Uncomputation failed on {k}')
    def read(name):
        value = np.zeros(size, np.int64)
        for i, q in enumerate(c.registers[name]):
            value |= bits(wires[q], size).astype(np.int64) << i
        return value
    if not np.array_equal(read('address'), np.arange(size)):
        raise ArithmeticError('Address modified')
    if 'output' in c.registers:
        if phase:
            raise ArithmeticError('Unexpected phase')
        return read('output'), read('supported').astype(bool)
    return bits(phase, size)
