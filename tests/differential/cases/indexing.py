"""Indexing, iterators, functions that select elements, and records."""

CASES = [
    # Values that overlap with the elements they are assigned to.
    "a = np.array([b'}Habc', b'abcd'], dtype='V4')\na[-1] = a[1:]",
    # Subclasses make the views that values are assigned to.
    "a = np.asmatrix(np.array)\na[np.array(0)] = (0, 1)",
    "m = np.matrix([[9, 3], [0, 0]])\nm[1] = [[3, 4]]",
    # An iterator converts values for index arrays without a subspace.
    "a = np.array([])\na[[]] = np.zeros(1, [('x', 'i'), ('y', 'f')])",
    "a = np.zeros((2, 3))\na[:, []] = np.zeros(1, [('x', 'i'), ('y', 'f')])",
    "a = np.zeros(3, 'm8')\na[[0, 1, 2]] = np.array(['NaT', '2000', '2001'], 'M8[M]')",
    "a = np.array([], 'm')\na[[]] = np.array('H', 'T')",
    "a = np.zeros(3, 'm8')\na[[0, 1]] = np.array([np.timedelta64(1, 's'), None], 'O')",
    # Arguments that are C integers, and other arguments that PyArg_Parse takes apart.
    "np.nditer([], buffersize=np.nan)",
    "np.nditer([1], buffersize=-2**63)",
    "np.nditer([1], buffersize=2**31)",
    "it = np.nditer([1], ['multi_index'])\nit.remove_axis(np.nan)",
    "np.diagonal(np.zeros((2, 2)), offset=2**31)",
    "np.zeros(0).flat >= np.ndarray",
    # Choices.
    "np.choose(1, [np.array('4-06-15', 'M'), np.array([], 'm')])",
    "np.choose([1, 0], [np.int8(1), 300])",
    # The state of iterators.
    "np.nditer([[[b'a'], [b'a']]], ['multi_index', 'buffered']).iterationneedsapi",
    "i, j = np.nested_iters([np.arange(3)], [[], []], ['buffered', 'delay_bufalloc', 'multi_index'])\nj.multi_index",
]
