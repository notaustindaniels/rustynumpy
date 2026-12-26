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
    "np.array([rational(1, 2)]).var()",
    "np.array([10**30], dtype=rational)",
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
]
