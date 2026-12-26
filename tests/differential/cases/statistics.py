"""Sorting, searching, sums and statistics."""

CASES = [
    # What is checked first, and which error is the one that is raised.
    "a = [[]]\nnp.searchsorted(a, 1, sorter='a')",
    "a = np.array(2, dtype=[])\na.argsort(2, descending=True)",
    "np.unpackbits(1.5, count=1.0)",
    "np.unpackbits(np.array([1], dtype='u1'), axis=2, count=1.0)",
    "np.nanargmin([['a', 1, 'a'], ['a', 'a', None]], axis=1)",
    "a = np.array(6)\na.round(1.0, foo=1)",
    "a = np.array([1])\na.partition(axis='x')",
    "a = np.array([1])\na.searchsorted(side=0)",
    "a = np.array([1])\na.take(axis='x')",
    "a = np.array([1])\na.astype(order='x')",
    "np.lexsort(np.dtype('i4,f8'), 1)",
    "np.trunc(np.array([(1.5, 2), 3], dtype=object))",
    "np.arange(6.0).getfield('x', foo=1)",
    "a = np.arange(3)\na.resize(3, refcheck=2**40)",
    "np.arange(3).choose([[1, 2, 3]], out=1, foo=1)",
    "np.fromstring(np.zeros((3, 4))[:, 0], axis=1)",
    "np.busdaycalendar(holidays='x', foo=1)",
    "np.promote_types('x')",
    "np.add.resolve_dtypes(casting='x')",
    "np.lib.array_utils.normalize_axis_index('x')",
    "np.random.default_rng(1).standard_exponential(dtype='i4', method=np.arange(2))",
    "np.arange(3).compress(np.ma.array([1, 0, 2]))",
    "np.arange(3).compress(np.array([[1]]).view(Subclass))",
    "np.array(['abc'], dtype=(np.str_, [])).dtype.itemsize",
    "np.zeros(2, dtype=np.dtype((np.bytes_, [])))",
    # Masked elements of parameters are not checked, unless all of them are masked.
    "np.random.default_rng(1).normal(0, np.ma.array([-1.0, 1.0], mask=[1, 0]))",
    "np.random.default_rng(1).zipf(np.ma.array([2.0], mask=[1]))",
    "np.random.default_rng(1).binomial(3, np.ma.array([2.0, 0.5], mask=[1, 0]))",
    "np.random.RandomState(1).poisson(np.ma.array([-1.0, 1.0], mask=[1, 0]))",
    "np.random.default_rng(1).uniform(np.ma.array([np.inf, 0.0], mask=[1, 0]), 1)",
    "np.array(dtype='x')",
    # Python suggests names that are similar to those of unexpected arguments.
    "np.eye(2).diagonal(axis=0)",
    "np.arange(3).cumsum(axi=0)",
    "np.eye(2).conj(axis=0)",
    "np.add(np.array(5, dtype='i2').view(Subclass), 1.5, dtype='u1', casting='unsafe')",
    "np.array([rational(1, 2)]).var()",
    "np.array([10**30], dtype=rational)",
    # Limits: 32 axes for older functions, and the size of an array, also for views.
    "np.sort(np.zeros((2,) + (1,) * 32), axis=0)",
    "np.packbits(np.zeros((1,) * 33, dtype='u1'))",
    "np.array(np.zeros((1,) * 33, dtype=object), dtype='S')",
    "np.broadcast_to(np.array('a'), (2**61, 0))",
    "np.zeros(0).reshape((2**60, 0))",
    "np.zeros((2**62, 0), dtype='i1').argmax(axis=0)",
    "np.random.default_rng(1).permutation(np.broadcast_to(1.0, (2**40, 2)))",
    "np.concatenate([np.asmatrix([[1, 2]]), [3]], axis=None)",
    "np.lexsort(np.broadcast_to(np.int8(1), 2**40))",
    "np.arange(3).choose(np.broadcast_to(np.int8(1), 2**40))",
    # Nothing is written if an array is assigned to itself.
    "a = np.broadcast_to(1, 3)\na.conj(a) is a, a.round(out=a) is a",
    # Common dtypes.
    "a = np.array([], dtype='m')\na.searchsorted(np.array(True))",
    "a = np.array(['2001'], dtype='M8[s]')\na.searchsorted(['a', 1])",
    "np.sort(tuple(np.array([[1], [0]], dtype='>u8')))",
    "np.pad(tuple(np.zeros(2, dtype=[('x', '>f4')])), 1)",
    "np.sum(1.5, dtype='>m8')",
    "np.nanmean(1.5, dtype='>U')",
    # Warnings.
    "np.maximum(np.array([np.float32(0.1)], dtype=object), np.nan)",
    # Values.
    "np.interp(True, [1, 6], [0.0, 0.0], left=0j)",
    "np.nanmedian(np.arange(12, dtype='>m8[s]'))",
    "np.trunc(np.array([(1.5,), 2], dtype=object))",
    "np.correlate(np.array([complex(np.inf, 1)]), [1])",
    # An order for which quicksort chooses bad pivots, until heapsort goes on.
    "i = np.arange(512)\na = np.append(i + i % 2 * 511, i * 2 + 1) // 3\nnp.argsort(a.astype('M8[s]'))",
    # Writing to a result of np.broadcast_arrays warns once, if and where NumPy looks at the flag.
    """
a = np.broadcast_arrays(np.zeros(1), np.zeros(3))[0]
np.take(np.arange(5.0), [0, 1, 2], out=a)
[a, a.flags.num]
""",
    """
a = np.broadcast_arrays(np.zeros((2, 3)), np.zeros((1, 1, 1)))[0]
np.take(np.arange(6.0).reshape(1, 2, 3), [0], 0, a, "wrap")
[a, a.flags.num]
""",
    "a = np.broadcast_arrays(np.zeros(1), np.zeros(3))[0]\nnp.take([1, 2], 0, out=a)",
    "a = np.broadcast_arrays(np.zeros(1), np.zeros(3))[0]\nnp.choose([0, 1], [1, 2], a)",
    """
a = np.broadcast_arrays(np.zeros(1), np.zeros(3))[0]
np.choose([0, 1, 0], [1.0, 2.0], a)
[a, a.flags.num]
""",
    """
a = np.broadcast_arrays(np.zeros(1), np.zeros(3))[0]
np.concatenate([[1.0], [2.0, 3.0]], out=a)
np.concatenate([[1.0], [2.0, 3.0]], axis=None, out=a)
[a, a.flags.num]
""",
    "a = np.broadcast_arrays(np.zeros(1), np.zeros(3))[0]\nnp.concatenate([[1j], [2.0, 3.0]], axis=None, out=a)",
    """
a = np.broadcast_arrays(np.zeros((2, 1)), np.zeros((2, 3)))[0]
np.add.at(a, ([0], [1]), 1.0)
np.add.at(a, [0], 1.0)
[a, a.flags.num]
""",
    "a = np.broadcast_arrays(np.zeros(1), np.zeros(3))[0]\nnp.add.at(a, [0, 1], a[:2])\na.flags.num",
    "a = np.broadcast_arrays(np.zeros(1), np.zeros(3))[0]\na.flat = [1.0, 2.0]\n[a, a.flags.num]",
    "a = np.broadcast_arrays(np.zeros(1), np.zeros(3))[0]\nnp.nditer([a, a], [], [['readwrite']] * 2)\na.flags.num",
    """
a = np.broadcast_arrays(np.zeros(1, "M8[D]"), np.zeros(3))[0]
np.busday_offset("2024-01-01", [1, 2, 3], out=a)
[a, a.flags.num]
""",
    # Subarrays whose elements overlap change places as a whole.
    """
a = np.broadcast_arrays(np.arange(3), np.zeros((2, 3)))[0]
np.random.RandomState(1).shuffle(a.T)
[a, a.flags.num]
""",
    """
a = np.broadcast_arrays(np.arange(5), np.zeros((2, 5)))[0]
np.random.default_rng(1).shuffle(a, axis=1)
[a, a.flags.num]
""",
    # What CPython says about keywords depends on how it calls a function that takes none.
    """
def messages(obj):
    for name in dir(type(obj)):
        if name[0] != "_" and callable(getattr(type(obj), name)):
            try:
                getattr(obj, name)(unknown=1)
            except TypeError as error:
                yield str(error)

a = np.ones((1, 1))
objects = [a, a.view(np.recarray), np.float64(1), np.dtype("i4"), np.nditer(a), a.flat, np.broadcast(a, 1), np.add]
[list(messages(obj)) for obj in objects]
""",
    "np.arange(3).conj(axis=0)",
    "np.rec.array((2.5,)).conj(axis=0)",
    "np.ma.array([1, 2]).transpose(axes=0)",
    "a = np.arange(3)\na._set_shape(shape=3)",
    "a = np.arange(3)\na.__array_finalize__()",
    "np.float64.__class_getitem__(item=3)",
    "np.dtype.__class_getitem__(1, 2)",
    # Bytes are a shape, but have no product.
    "np.random.RandomState(1).choice(5, b'x')",
    "np.random.default_rng(1).choice([], np.bytes_(b'x'))",
    "np.random.default_rng(1).integers(5, size=b'')",
    "np.random.default_rng(1).random(b'\2\3')",
]
