"""Dtypes, casts and making arrays."""

CASES = [
    # Descriptions of dtypes.
    "np.dtype('>()')",
    "np.dtype({'names': 5, 'formats': []})",
    "np.dtype('i4', metadata=5)",
    "np.dtype('M8') is np.dtype('M8')",
    "[np.dtype(text) for text in ['m 8', '>M08', 'm +8']]",
    "np.dtype(('V', 0)).isbuiltin",
    "np.dtype((np.record, 'i4,f8'))",
    "np.dtype({'names': ['a', 'b'], 'formats': ['O', 'V'], 'offsets': [0, 7], 'itemsize': 'b'})",
    # Dtypes with fields that are not void, and subarrays with fields.
    "d = np.dtype((('i4', (2,)), [('a', 'i8')]))\n(d.shape, d.subdtype, d.names, d.fields, d.base)",
    "d = np.dtype(('f8', [('a', 'i4'), ('b', 'i4')]))\n(hash(d) == hash(np.dtype('f8')), d['b'], d[['b']], len(d))",
    "d = np.dtype([('a', ('i4', [('x', 'i2'), ('y', 'i2')]))]).newbyteorder()\n(d, d.isnative, d['a'].fields)",
    "d = np.dtype(('i4', [('x', 'i2'), ('y', 'i2')]))\nd.names = ('b', 'c')\nd.fields",
    # The keys of `fields`.
    "d = np.dtype([(('t', 'a'), 'i4'), ('b', 'f4')])\nd.names = ('x', 'y')\ndict(d.fields)",
    "dict(np.dtype([(('t', 'a'), 'i4'), ('b', 'f4')]).newbyteorder().fields)",
    "dict(np.dtype([((1, 'a'), 'i4'), ('b', 'f4')])[['a']].fields)",
    # Attributes and methods of dtypes.
    "np.dtype('i4').type = 1",
    "np.dtype('i4').newbyteorder(x=1)",
    "np.dtypes.Float64DType(x=1)",
    "d = np.dtype('i4', copy=True)\nd.__setstate__((3, 'é', None, None, None, -1, -1, 0))",
    "d = np.dtype([('a', 'i4')], copy=True)\nd.__setstate__((1, '|', None, ('x',), None, 8, 1))\nd",
    "d = np.dtype('V8', copy=True)\nd.__setstate__((3, '|', (np.dtype('i4'), 2.5), None, None, 8, 1, 0))",
    "d = np.dtype('O', copy=True)\nd.__setstate__(('|', None, None, -1, -1))\n(d, d.flags)",
    "import pickle\nd = np.dtype(('M8[s]', 0))\nd = pickle.loads(pickle.dumps(d))\n(d.shape, d.itemsize)",
    "d = np.dtype('V8', copy=True)\nd.__setstate__((3, '|', (np.dtype('i4'), [2]), None, None, 8, 1, 0))",
    "d = np.dtype('V8', copy=True)\nd.__setstate__((3, '|', False, ('a',), {'a': (5, 1)}, 8, 1, 0))",
    "np.dtype({'names': iter([]), 'formats': [], 'itemsize': 5})",
    "np.dtype({'names': np.dtype('i4'), 'formats': []})",
    "np.dtype('i4,i4')[[np.str_('a')]]",
    "np.dtype('i4,i4')[[np.str_('f0'), 'f0']]",
    "memoryview(np.zeros(2, [('a\\0b', 'i4')])).format",
    "class NA:\n    def __repr__(self):\n        raise ValueError('no')\n    def __str__(self):\n        return 'x'\n"
    "np.dtypes.StringDType(na_object=NA()).coerce",
    "class NA:\n    def __str__(self):\n        return '\\udc80'\nnp.dtypes.StringDType(na_object=NA())",
    "class NA(str):\n    def __repr__(self):\n        return '\\udc80'\nnp.dtypes.StringDType(na_object=NA()).str",
    # Text with fields has a size, even if it is zero.
    "np.zeros(2, ('U', [])), np.dtype((('S', []), 3)), np.can_cast('U3', ('U', []))",
    "np.array(['a', 'bc'], 'T').astype(('S', []))",
    "np._core.multiarray.scalar(np.dtype([]))",
    # Classes that extend the type of a scalar and have another base before it.
    "class M(float):\n    pass\nclass A(M, np.float64):\n    pass\nnp.dtype(A), np.array(A(1.5))",
    "class M(str):\n    pass\nclass A(M, np.str_):\n    pass\nnp.dtype(A), np.array(A('ab'))",
    "class M:\n    pass\nclass A(M, np.float32):\n    pass\na = A(1.5)\na.dtype, a.itemsize, np.array([a]), a + np.int64(1)",
    "np.clongdouble(1, 2)",
    "np.longdouble(b'1\\x002') == 1  # exact",
    "np.array(np.inf, 'g').astype('f4', casting='same_value')",
    # Relations between dtypes.
    "np.can_cast('i4', 'i8', casting='same_value')",
    "np._core._multiarray_umath._is_view_safe_cast('i4', 'i4')",
    "np.result_type(3)",
    "np.result_type(np.dtype('i4'), np.dtype('i4'), np.dtype('i4')) is np.dtype('i4')",
    "list(np._core.numerictypes.sctypeDict)[:20]",
    # Layouts of arrays with subarray dtypes and with items of size 0.
    "np.zeros((2, 3), ('i4', (2, 2)), order='F')",
    "np.zeros_like(np.zeros((2, 3), order='F'), dtype=('i4', (2, 2)))",
    "np.zeros((2, 3), 'V0', order='F')",
    "np.zeros((3, 1), 'S0', order='F').astype('V0')",
    # Casts.
    "np.zeros(1, [('a', 'S3')]).astype(('f8', {'r': ('f', 0), 'i': ('f', 4)}))",
    "np.array([(1, 2)], '>i2,i4').astype('T')",
    "np.array([b'\\xff']).astype('c16')",
    "np.array(((b'\\xff',), 1), dtype='M8')",
    # Bytes that belong to several elements or fields change places several times.
    "a = np.arange(4, dtype='i2')\nnp.lib.stride_tricks.as_strided(a, (3, 2), (2, 2)).byteswap(True)\na",
    "a = np.zeros(1, {'names': 'ab', 'formats': ['i4', 'i2'], 'offsets': [0, 0]})\na['a'] = 1\na.byteswap()",
    "a = np.array([(1, 'a', 2)], [('x', 'i2'), ('y', 'T', 2), ('z', 'i2')])\na.byteswap(True)",
    "class A(np.ndarray):\n    def __array_finalize__(self, obj):\n        print(type(obj))\n"
    "np.array('-', 'T').view(A).byteswap()",
    "a = np.array([b'n', b'nan', b'a'])\nnp.copyto(a, np.array(['-', '١', '1'], 'T'))",
    "a = np.array(8, dtype='u1')\nnp.copyto(a, np.array('70000', 'T'), casting='unsafe')",
    "a = np.array([['3', '-', 'T'], ['x', 'a', 'T']]).T\na.astype((np.float64, 2))",
    "np.broadcast_to([1, 2], (3, 2)).byteswap()",
    "class A:\n    def __getattr__(self, name):\n        raise RuntimeError(name)\nnp.array([A()], 'M8')",
    # The memory of arrays.
    "a = np.array([[1, 2], [3, 4]], 'i1').T\n[a.tobytes(order) for order in 'CFAK']",
    "a = np.array([['a', 'b'], ['c', 'd']]).T\n[a.tobytes(order) for order in 'CFAK']",
    "import pickle\npickle.loads(pickle.dumps(np.zeros((2, 0, 3)))).strides",
    "import pickle\npickle.loads(pickle.dumps(np.zeros((2, 3), 'V0')))",
    "import pickle\npickle.loads(pickle.dumps(np.zeros(2, '>M8[s]'))).dtype.byteorder",
    "import pickle\npickle.loads(pickle.dumps(np.zeros(2, ('>f4', [('a', 'i2'), ('b', 'i2')]))))",
    "np.arange(3).__reduce_ex__()",
    # Array protocols.
    "memoryview(np.zeros((2, 0, 3), 'i4')).strides",
    "np.array(['ab', 'c']).__array_struct__",
    "class A:\n"
    "    __array_interface__ = {'typestr': '<f8', 'shape': (2,), 'data': b'', 'offset': 'x', 'strides': ()}\n"
    "np.array(A())",
    "class A:\n    __array_interface__ = {'typestr': 'S0', 'shape': (2,), 'data': (0, False)}\nnp.array(A())",
    "np.frombuffer(b'abcdefgh', count=2**63 - 1)",
    "np.zeros(2, device='\\udc80')",
    "np._core.multiarray._reconstruct(None, (0,), b'b')",
    # Ranges.
    "np.arange(2 ** 63)",
    "np.arange('2001', '2002', dtype='>M8[M]')",
]
