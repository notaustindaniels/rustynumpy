"""Small regressions found by replaying the NumPy 2.5.3 recordings."""

CASES = [
    # Unsized output descriptors need the integer's actual storage type.
    "np.concatenate([2**63], axis=None, dtype='S', casting='unsafe')",
    "np.concatenate([2**70], axis=None, dtype='U', casting='unsafe')",
    "np.concatenate([2**70, np.ones(1)], axis=None, dtype='V', casting='unsafe')",
    # A repeated index still selects multiple elements.
    "i = np.broadcast_to(np.array([[0], [1]], dtype='i2'), (2, 3))\nnp.arange(2)[i]",
]

CASES += [
    # A Python scalar contributes a class but no concrete descriptor.
    "np.linspace(np.array([1, 2], dtype='>f4'), 9, 7, retstep=True)",
    "np.linspace(np.array([1, 2], dtype='>f4'), 9, 0, retstep=True)",
    "np.linspace(np.array([1, 2], dtype='>f4'), np.array(9, dtype='>f4'), 7)",
]

CASES += [
    # The format is local to the active Python context, including casts.
    f"""a = np.array([0.1, 2/3], dtype='{source}')
with np.printoptions(legacy='1.13'):
    b = a.astype('{target}')
b, a.astype('{target}')"""
    for source in ("f2", "f4", "f8", "c8", "c16")
    for target in ("S32", "U32", "T")
]

CASES += [
    # Multiplication order is observable even when the results agree.
    """
def products():
    calls = []
    class V(int):
        def __mul__(self, other):
            calls.append((int(self), other))
            return int(self) * other
    a = np.array([V(i) for i in range(4)], dtype=object).reshape(2, 2)
    b = np.arange(8, dtype=object).reshape(2, 2, 2)
    return np.dot(a, b), calls
products()
"""
]

CASES += [
    # List construction during promotion regenerates names of renamed fields.
    "d = np.dtype([('x', 'i4')])\nd.names = ('',)\nnp.promote_types(d, d)",
    "a, b = (np.dtype([('x', 'i4')]) for _ in range(2))\na.names = b.names = ('',)\nnp.promote_types(a, b)",
    "d = np.dtype([('x', 'i4'), ('y', 'i4')])\nd.names = ('', 'f0')\nnp.promote_types(d, d)",
    "d = np.dtype([(('T', 'x'), 'i4')])\nd.names = ('',)\nnp.promote_types(d, d)",
]
