"""Ufuncs, operators and scalars."""

CASES = [
    # Which loop is used. That for a single number is known after the first call.
    "np.square(complex(7.82, 7.86))\nnp.square(complex(7.82, 7.86))",
    "np.equal('a', 'b', signature='mm->?')",
    "np.equal('a', 'b', signature=('m', 'm', None))",
    "np.add('a', 'b', signature='mM->M')",
    # Objects.
    "np.floor(np.array([(1.5,), None], 'O')[:1])",
    "np.ceil(np.array([(), None], 'O')[:1])",
    "class C:\n    conjugate = 1\nnp.vdot(np.array([C()]), np.array([C()]))",
    # Reductions.
    "np.add.reduce(0, out=(None,))",
    "np.fmin.reduce(1e+39, dtype='i')",
    "np.maximum.reduce([[1e39, 1]], dtype='i', axis=())",
    "np.divide.reduceat(np.array([[1, 'a', 1, b'x']], 'O'), [0, 2, 3], axis=1)",
    "np.divide.reduceat(np.array([1, 'a', 1, b'x'], 'O'), [0, 2], out=np.zeros(2, 'O'))",
    # ufunc.at.
    "a = np.array([complex(1.5, -4.22)])\nnp.multiply.at(a, True, complex(1.5, -4.22))",
    "a = np.array([complex(7.82, 7.86)])\nnp.square.at(a, -1)",
    "f = np.frompyfunc(divmod, 2, 1)\na = np.array([1, 2, 3])\nf.at(a, [0, 1, 2], [1, 0, 1])",
    "f = np.frompyfunc(lambda x, y: 'a', 2, 1)\na = np.array([1, 2, 3])\nf.at(a, [0, 1], 1)",
    "a = np.array(['', '', ''], 'S')\nnp.add.at(a, [0, 1, 2], ['a', '\\xe4', '\\xfc'])",
    # Signalling NaNs.
    r"np.not_equal(np.frombuffer(b'\0\0\xa0\x7f' * 40, 'c8'), 0)",
    r"np.logical_not(np.frombuffer(b'\0\0\xa0\x7f' * 20, 'f4'))",
    r"np.logical_and(np.zeros(1, 'c8'), np.frombuffer(b'\0\0\xa0\x7f' * 2, 'c8'))",
    r"np.less(1, np.frombuffer(b'\0\0\0\0\0\0\xa0\x7f', 'c8'))",
    r"np.ceil(np.frombuffer(b'\0\x7d' * 20, 'f2'))",
    r"np.frexp(np.frombuffer(b'\0\0\xa0\x7f' * 20, 'f4'))",
    r"np.fmin(np.frombuffer(b'\0\0\xa0\x7f' * 20, 'f4'), 2)",
    r"np.fmax(np.frombuffer(b'\0\0\xa0\x7f' * 20, 'f4')[::-1], 2)",
    # Errors of single elements, after which the others are calculated, or not.
    "a = np.array([1, 2, 3, 4], 'i4')\nnp.multiply.at(a, [0, 1, 2, 3], np.array(['3', 'b', 'a', '2'], 'T'))",
    "a = np.array([1, 2, 3, 4], 'i4')\nnp.multiply.at(a, [0, 1, 2, 3], ['3', 'b', 'a', '2'])",
    "a = np.array(['1', None, '3', None], np.dtypes.StringDType(na_object=None))\nnp.maximum.at(a, [0, 1, 2, 3], '2')",
    "a = np.arange(4)\nnp.power.at(a, [0, 1, 2, 3], [1, -1, 2, 3])",
    # NumPy copies a buffer to the output, of which it has only written the first element.
    "attempt(np.power, True, [[2], [-1]], out=np.array([[b'a'], [b'b']]))",
    "out = np.array(4, 'u1')\nnp.multiply.reduce([4, 3], out=out, dtype=np.dtypes.StringDType)",
    # Comparisons of arrays that have no common dtype.
    "0.0 != np.asfortranarray([['N', 0], ['N', 0]])",
    "np.zeros((2, 3, 4)).transpose(2, 0, 1) != np.array('a')",
    "class C(np.ndarray):\n    pass\n'a' != np.array([]).view(C)",
    # np.frompyfunc and np.errstate.
    "np.frompyfunc(1, 1.0)",
    "np.frompyfunc(max, nin=1, nout='a', spam=2)",
    "np.frompyfunc(max, 10**10, np.int64(2))",
    "class C:\n    write = 1\nwith np.errstate(invalid='log', call=C):\n    np.subtract(np.inf, np.inf)",
    # Scalars.
    "max(np.float32(np.nan), np.float32(1))",
    "np.vectorize(max)(np.array(1.5, dtype='f'), np.complex64(np.nan))",
    "'d' // np.complex128()",
    "divmod(np.complex64(), ())",
    "np.complex64() % 1e+39",
    "1 // np.float16(-0.0)",
    "np.format_float_positional(np.bytes_())",
    "np.format_float_scientific(np.str_('1'))",
    "np.bytes_().__sizeof__()",
    # A signalling NaN raises a flag where NumPy does not clear it.
    "a = np.array([0x7FF0000000000001, 0], 'u8').view('c16')\na == a, a != a, np.logical_not(a), np.logical_and(a, a)",
    "a = np.array([0x7FF0000000000001], 'u8').view('f8')\na == a, np.logical_not(a), np.logical_and(a, a), np.logical_xor(a, a)",
    # Arguments with integers.
    "np.nditer([1], buffersize=1.5)",
    "np.nditer([1], flags=['multi_index']).remove_axis(2**31)",
]
