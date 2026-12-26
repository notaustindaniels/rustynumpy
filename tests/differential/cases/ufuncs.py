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
    r"[part.tobytes() for part in np.modf(np.frombuffer(b'\0\0\xa0\x7f', 'f4'))]",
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
    # Attributes.
    "np.add.__dict__ = {}",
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
    # The initial value has been written if the warning about its conversion is an exception.
    "__import__('warnings').simplefilter('error')\nout = np.array([2, 3])\n"
    "np.logaddexp.reduce([[np.inf], [3.0]], 1, out=out)",
    # Some functions only accept 32 dimensions, although arrays can have 64.
    "a = np.ones((2,) + 32 * (1,), '?')\n[attempt(f, a, 0) for f in [np.sort, np.argsort, np.packbits]]",
    "a = np.ones((2,) + 32 * (1,))\nattempt(np.dot, [1], a), attempt(np.lexsort, (a,), 0), np.dot(a, 2).ndim",
    "a, b = np.ones(33 * (1,), 'U'), [1]\nfor i in range(70): b = [b]\nattempt(np.broadcast, a, b), attempt(np.char.join, a, b)",
    "a = np.ones(33 * (1,), 'O')\nattempt(a.__reduce__), attempt(a.astype, 'S')",
    # What subclasses get to see, and results of their type.
    "class C(np.ndarray):\n    def __array_finalize__(self, obj): print(self.shape, np.shape(obj))\n"
    "a = np.ones((2, 3)).view(C)\na.T.shape, a.swapaxes(0, 1).shape",
    "class C(np.ndarray):\n    pass\ntype(np.datetime_as_string(np.array(['2000'], 'M8[D]').view(C))).__name__",
    # Large operands without a name are overwritten, which shows in the order of axes and bytes.
    "a, b = np.ones((600, 100), order='F'), np.ones((600, 100))\n"
    "a + b, a + a + b, b + (a + a), b - (a + a), (a + a) * (b + b), -(a + a) / b, (a + b) + (a + a)",
    "a = np.ones(70000, '>f4')\n"
    "a + 1, a.copy() + a, 2 - a.copy(), a.copy() - np.int8(2), a.copy() ** 2, a.copy() ** .5, +a.copy()",
    "a = np.ones(70000, '>i4')\na.copy() / a, a.copy() // a, a.copy() % a, ~a.copy(), a << a.copy(), a.copy() >> a",
    "a = np.ones(300000, '?')\n(a & a) ** 2",
    "a = np.ones(70000, '>i4')\na.copy() + a[:1], a.copy()[None] + a, a.copy() + np.array(1, '>i2').view(Subclass)",
    # But not if they are in an array of objects.
    "a = np.array([None, 1])\na[0] = np.ones(40000)\nb = a + 1\na[0][0], b[0][0]",
    # There is no cast from floats to a dtype of NumPy's tests.
    "a = np.array([rational()])\nattempt(np.add.at, a, [], 1.5), attempt(np.maximum.at, a, 0, np.array(5, 'u4')), a",
    # Arguments are converted before unknown ones are looked for, which have hints.
    "attempt(np.dtype, 'i4', cop=True), attempt(np.dtype, 'i4', metadata=1, cop=True)",
    "attempt(np.busdaycalendar, 1, spam=2), attempt(np.is_busday, 1, 2, spam=3), attempt(np.busday_offset, 1)",
    "attempt(np.nditer, 1, 2, spam=3), attempt(np.nditer, 1, flag=3), attempt(np.packbits, [1], axs=0)",
    "attempt(np.unravel_index, 1, 'a', ordr='C'), attempt(np.ravel_multi_index, (1,), 2, ordr='C')",
    # Names in messages.
    "a = np.zeros((2, 2))\nattempt(a.__reduce_ex__), attempt(a.__reduce_ex__, 1, 2), attempt(a.diagonal, axis=1)",
    "attempt(np.dtypes.StringDType().__reduce__, 1), attempt(np.float64.__class_getitem__), attempt(np.ndarray.__class_getitem__, 1, 2)",
    "attempt(np.dtype.__reduce__, np.dtypes.StringDType())",
    # Products of a single number in the unused part of a vector raise flags.
    "a = np.array(1.5e308 + 1.5e308j)\n[a * np.ones(n) for n in [1, 2, 3]], np.array(1 + 0j) * a, a * np.array(1 + 0j)",
    "a = np.full(4, 3e38 + 3e38j, 'F')\n[a[:n] * a.dtype.type(1) for n in range(5)], np.ones(3, 'F') * a[0], a[::-1] * a[0] * 0",
    # Names of fields are pickled once.
    "import pickle\nd = np.dtype({'names': ['x y', 'b'], 'formats': ['i4', 'f8'], 'titles': ['t t', None]})\n"
    "pickle.dumps(d, 0), pickle.dumps(np.zeros(2, d), 1), d.fields['x y'][2] is list(d.fields)[1]",
    # `str_` has another text than `__str__` returns.
    "class C(np.str_):\n    def __str__(self): return 'S'\n"
    "c = C('ab')\nc.item(), c.view(), c.tobytes(), c.byteswap(), attempt(int, c), np.array(c), np.array([c, 'x'])",
    # Functions are released together with what refers to them.
    "import weakref\ndef f(*args): pass\nwith np.errstate(all='call', call=f): r = weakref.ref(f)\ndel f\nr() is None",
    "import weakref\ng = lambda x: x\nf = np.frompyfunc(g, 1, 1)\n"
    "r, info = weakref.ref(g), f._resolve_dtypes_and_context((np.dtype('O'), None))\ndel f, g, info\nr() is None",
    # The memory of arrays for `tracemalloc`.
    "import tracemalloc\ntracemalloc.start()\n"
    "a, b, c = np.zeros(1000), np.zeros(0), np.arange(6.0)\nc.resize(9, refcheck=False)\ndel b\n"
    "domain = tracemalloc.DomainFilter(True, np.lib.tracemalloc_domain)\n"
    "traces = tracemalloc.take_snapshot().filter_traces([domain]).traces\ntracemalloc.stop()\n"
    "sorted(trace.size for trace in traces)",
    # `np.broadcast` stands for all of its arrays.
    "attempt(lambda: np.char.array(['%s', '%s %s']) % np.broadcast(1, 2))",
    "b = np.broadcast(*[1] * 40)\nattempt(np.broadcast, b, b), attempt(np.broadcast, b, b, [[], [1]]), np.broadcast(b, 2).numiter",
    # Structures and numbers cannot be converted to each other.
    "a = np.zeros(3, 'i4,f8')\nattempt(np.logical_and.at, a, [[0, 1], [1, 0]], np.float32(1))",
    "a = np.zeros(3)\nattempt(np.add.at, a, [[0, 1], [1, 0]], np.zeros(1, 'i4,f8'))",
    # Arguments with integers.
    "np.nditer([1], buffersize=1.5)",
    "np.nditer([1], flags=['multi_index']).remove_axis(2**31)",
]
