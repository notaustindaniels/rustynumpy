"""Dtypes, casts and making arrays."""

CASES = [
    # Descriptions of dtypes.
    "np.dtype('>()')",
    "np.dtype({'names': 5, 'formats': []})",
    "np.dtype('i4', metadata=5)",
    "np.dtype('M8') is np.dtype('M8')",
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
    # Relations between dtypes.
    "np.can_cast('i4', 'i8', casting='same_value')",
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
    "np.array('-', 'T').byteswap()",
    "a = np.array([b'n', b'nan', b'a'])\nnp.copyto(a, np.array(['-', '١', '1'], 'T'))",
    "a = np.array([['3', '-', 'T'], ['x', 'a', 'T']]).T\na.astype((np.float64, 2))",
    "np.broadcast_to([1, 2], (3, 2)).byteswap()",
    "class A:\n    def __getattr__(self, name):\n        raise RuntimeError(name)\nnp.array([A()], 'M8')",
    # Array protocols.
    "memoryview(np.zeros((2, 0, 3), 'i4')).strides",
    "np.array(['ab', 'c']).__array_struct__",
    "class A:\n"
    "    __array_interface__ = {'typestr': '<f8', 'shape': (2,), 'data': b'', 'offset': 'x', 'strides': ()}\n"
    "np.array(A())",
    "class A:\n    __array_interface__ = {'typestr': 'S0', 'shape': (2,), 'data': (0, False)}\nnp.array(A())",
    # Ranges.
    "np.arange(2 ** 63)",
    "np.arange('2001', '2002', dtype='>M8[M]')",
]
