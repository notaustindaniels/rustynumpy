"""Differences that the generator for masked arrays found."""

# A class that takes note of its new instances
OWN = """class Own(np.ndarray):
    def __array_finalize__(self, origin):
        seen.append((type(origin).__name__, self.shape, self.dtype))
seen = []
m = np.array([2, 0, 1], 'i2').view(Own)
{}
del Own"""

CASES = [
    # The operand that determines the class of a product
    "np.inner(np.ma.masked, np.ma.array([2.0, 4.0], mask=[1, 0]))",
    "np.dot(np.ma.masked, np.ma.array([], fill_value=7))",
    "np.dot(np.ma.array([[2.0]], fill_value=7), np.ma.array([[1.0, 2.0]], fill_value=8, mask=[0, 1]))",
    # Calls of `__array_finalize__` for temporary arrays
    "m = np.array(0)\nm.put(0, np.ma.array(complex(), fill_value=0.0))",
    "np.add(np.ma.array(np.zeros(3, 'i4,f8')), None)",
    "np.power(np.ma.array(np.zeros((), 'i4,f8')), None)",
    "np.logical_or(np.ma.array(5), 6)",
    # The message has all arguments
    "np.result_type('m8', 'm8', 'f8')",
    # `in` does not use the method `any`
    "np.ma.masked in np.ma.array([1, 2], mask=[0, 1])",
    "np.arange(64).reshape((4, 4, 4)).transpose([1, 2, 0]).byteswap()",
    "np.broadcast_to([1.0, 2.0], (2, 2)).byteswap()",
    "a = np.array([[b'abcd', b'efgh']], 'V4')\na[0, 1] = a",
    "a = np.array([None, 2.5], 'O')\na[0] = (1.5,)\nnp.floor(a), np.ceil(a), np.trunc(a)",
    "np.ma.floor(np.array([(1, 2), 2.5], 'O'))",
    "np.compress(np.ma.array([0.0, 1.0, 2.0]), [1, 2, 3])",
    "np.compress(np.matrix([0, 2, 1]), [1, 2, 3])",
    "np.ravel_multi_index((np.ma.array([2]), [1]), (9, 9))",
    # The fill value of the array that is written back has to be converted
    "a = np.ma.array(np.zeros(3, 'f4'), fill_value=1e300)\nnp.take(np.arange(5.0), [0, 1, 2], out=a)",
    # Copies are instances of the same class
    *map(
        OWN.format,
        [
            "m.put(m, m)",
            "m[m] = m",
            "np.arange(5).take(m, out=m)",
            "np.arange(5).compress(m)",
            "np.arange(5).flat[m] = m",
            "np.choose(m, [m, m[::-1], 2.5])",
            "np.choose([0, 1], np.arange(4).reshape(2, 2).T.view(Own))",
            "np.putmask(m, m, m)",
            "np.place(m, m, m)",
            "np.argmax([[1, 2, 3]], axis=0, out=m)",
        ],
    ),
]
