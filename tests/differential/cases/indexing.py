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
    # Values for datetimes without a unit are converted to one with a unit.
    "np.put(np.zeros(3, 'm8'), 2, np.array(2, [('x', 'i'), ('y', 'f')]))",
    "np.put(np.zeros(0, 'm8'), (), np.array('NaT', 'm8[s]'))",
    "a = np.array(0, 'm8')\nnp.put(a, 1, np.array(7, 'm8[Y]'), mode='clip')",
    "a = np.zeros(2, '>m8')\nnp.put(a, 1, np.array([7], 'm8[Y]'))",
    "a = np.zeros(2, 'm8')\nnp.place(a, [True, False], np.array([7], '>m8[Y]'))",
    "a = np.zeros(2, 'M8')\nnp.putmask(a, [True, False], ['2000-01-01', '2001'])",
    "a = np.zeros(2, 'm8')\na.flat = np.array([7], '>m8[Y]')",
    "a = np.zeros((2, 3), 'm8')\na.flat[2:1:2] = np.zeros(0, [('x', 'i'), ('y', 'f')])",
    # Arguments that are C integers, and other arguments that PyArg_Parse takes apart.
    "np.nditer([], buffersize=np.nan)",
    "np.nditer([1], ['f_index\\0'], [['copy\\0x', 'readonly']]).index",
    "np.nditer([1], ['x\\0y'])",
    "np.nditer([1], buffersize=-2**63)",
    "np.nditer([1], buffersize=2**31)",
    "it = np.nditer([1], ['multi_index'])\nit.remove_axis(np.nan)",
    "np.diagonal(np.zeros((2, 2)), offset=2**31)",
    "np.zeros(0).flat >= np.ndarray",
    # Choices.
    "np.choose(1, [np.array('4-06-15', 'M'), np.array([], 'm')])",
    "np.choose([1, 0], [np.int8(1), 300])",
    "np.choose(0, [2**64])",
    "np.choose(0, [2**63, np.uint64(1)])",
    "np.choose(0, [np.array(1, 'l'), np.array(1, 'q')])",
    "np.choose([0, 0], [2**63])",
    "np.concatenate([2**63], axis=None)",
    # The state of iterators.
    "np.nditer([[[b'a'], [b'a']]], ['multi_index', 'buffered']).iterationneedsapi",
    "i, j = np.nested_iters([np.arange(3)], [[], []], ['buffered', 'delay_bufalloc', 'multi_index'])\nj.multi_index",
    "i, j = np.nested_iters([np.zeros((3, 0))], [[0], [1]], ['buffered', 'delay_bufalloc', 'zerosize_ok'])\nj.finished",
    "i, j = np.nested_iters([np.zeros(0)], [[], []], ['zerosize_ok'])\n[x.copy() for x in i.itviews]",
    "it = np.nditer([[1]], ['multi_index'])\nit.multi_index = np.array(1.5)",
    "it = np.nditer([[1, 2], [[1], [2]]], ['ranged'])\n[attempt(it.enable_external_loop), attempt(next, it), it.iternext()]",
    # Iterators that cannot be made write back the copies that there are already.
    "b = np.array([0.1, 0.2])\nx = attempt(np.nested_iters, [[1.0, 2], b], [[0], []], ['buffered'],"
    " [['readonly'], ['readwrite', 'updateifcopy']], ['i4', 'f4'], casting='same_kind')",
    "b = np.array([0.1])\nx = attempt(np.nditer, [np.broadcast_to(1, (2**40, 1)), np.broadcast_to(1, 2**40), b],"
    " ['multi_index', 'reduce_ok'], [['readonly'], ['readonly'], ['readwrite', 'updateifcopy']],"
    " [None, None, 'f4'], casting='same_kind')",
    # Iterators that share a copy: the outer one writes it back.
    "a = np.arange(6.).reshape(2, 3)\ni, j = np.nested_iters([a], [[0], [1]], [], [['readwrite', 'updateifcopy']], ['i8'],"
    " casting='unsafe')\nfor _ in i:\n    for _x in j:\n        _x[...] += 1\n"
    "j.close()\nx = i.operands[0].flags.writebackifcopy\ni.close()\nx",
    "a = np.arange(3.)\nit = np.nditer(a, [], ['readwrite', 'updateifcopy'], 'i8', casting='unsafe')\nit[0] = 7\n"
    "it.operands[0].flags.writebackifcopy = False\nit.close()",
    # Converting an index or a value can change the array or the iterator.
    "a = np.arange(6).reshape(2, 3)\na[Index(2, lambda: setattr(a, 'shape', (3, 2)))]",
    "a = np.arange(6).reshape(2, 3)\na[1, Index(2, lambda: setattr(a, 'shape', (3, 2)))] = 7",
    "a = np.arange(6).reshape(2, 3)\na.item(Index(2, lambda: setattr(a, 'shape', (3, 2))), 1)",
    "a = np.zeros(3)\na[[], [], Index(1, lambda: a.fill(1)):]",
    "a = np.zeros(3)\na.view(Subclass)[Index(1, lambda: a.__iadd__(1)):] = 7",
    "a = np.arange(4)\nnp.put(a, Index(2, lambda: setattr(a, 'dtype', 'V8')), 'x')",
    "it = np.nditer(np.arange(4), ['c_index', 'ranged'])\nit.index = Index(2, lambda: next(it))\n"
    "x = it.iterindex\nit.iterrange = Index(1, it.reset), Index(3, lambda: next(it))\nx, it.value.copy()",
    "it = np.nditer(np.zeros((2, 3)), ['multi_index'])\nit.multi_index = 1, Index(1, lambda: next(it))",
    "a = np.zeros(3)\nit = np.nditer(a, [], ['writeonly'])\nit[Index(0, lambda: next(it))] = Index(7, lambda: next(it))",
    # Swapping bytes in place, if fields or elements share them.
    "np.array([(5, 7)], {'names': ['a', 'b'], 'formats': ['i4', 'i2'], 'offsets': [0, 3]}).byteswap()",
    "a = np.array([1, 2], 'i2')\nnp.lib.stride_tricks.as_strided(a, (2, 3), (2, 0)).byteswap(True)",
    # How much has been written before an error depends on the alignment of both arrays.
    "a = np.zeros(4, 'S5')\na[np.array([True] * 4)] = np.array(['1', '2', 'é', '4'])",
    "a = np.zeros(4)\na[np.array([True] * 4)] = np.array(['1', '2', 'é', '4'], 'U3')",
    "a = np.zeros((1, 4))\na[[0]] = np.array(['1', '2', 'é', '4'], 'U3')",
    "a = np.zeros((1, 4), 'S4')\na[[0]] = np.array(['1', '2', 'é', '4'])",
    "a = np.array([b'1', b'xyzzy'])\nb = np.zeros(2, 'm8[Y]')\nwith np.nditer([a, b], ['buffered', 'external_loop'],"
    " ['readwrite'], a.dtype, casting='unsafe') as it:\n    for _x, _y in it:\n        _y[...] = _x",
    # An element of an iterator is an array of length 1 for an assignment.
    """
a, b, c = np.zeros(4, 'O'), np.zeros(4), np.zeros(4, 'i4,f8')
it = np.nditer([a, b, c], ['refs_ok'], [['readwrite']] * 3)
values = [5], [[5]], [6, 7], []
[[attempt(it.__setitem__, i, x) for i in range(3)] for _, x in zip(it, values)]
""",
    """
a, b = np.zeros(6), np.zeros(6, 'O')
it = np.nditer([a, b], ['refs_ok', 'external_loop', 'buffered'], [['readwrite']] * 2, buffersize=2)
[[attempt(it.__setitem__, i, x) for i in range(2)] for _, x in zip(it, ([5], [5, 6], [5, 6, 7]))]
""",
    "it = np.nditer([0.0])\nit[:1] = np.array(1.5)",
    # What is offered after a reset if the range is empty is left over.
    """
a = np.array([6, 9, 1, 6, 7])
it = np.nditer(a, ['buffered', 'ranged'], ['readwrite'])
it.iterrange = 4, 4
it.reset()
x = next(it).copy()
it[0] = 77
""",
    # What the buffers of strings hold after they have been written back.
    """
a = np.array(['1', '2', '3', 'a string that is not short', '4', '5'], 'T')
b, c = a.astype('S30'), a.astype(object)
flags = [['readwrite'], ['writeonly'], ['readwrite']]
it = np.nditer([a, b, c], ['buffered', 'refs_ok'], flags, 'T', casting='unsafe', buffersize=4)
seen = next(it), next(it), next(it), next(it)
b_was_set = [x[1].__setitem__((), str(i)) for i, x in enumerate(seen)]
result = [str(seen), next(it) and None, str(seen), next(it) and None, attempt(next, it), str(seen)]
""",
    """
a, mask = np.array(['a', 'b', 'c', 'd'], 'T'), np.array([True, False, False, True])
flags = [['readwrite', 'writemasked'], ['readonly', 'arraymask']]
it = np.nditer([a, mask], ['buffered', 'refs_ok'], flags, ['T', '?'])
x = [next(it)[0] for _ in range(4)]
attempt(next, it), str(x)
""",
    # After an error, `next()` finds nothing any more, but `iternext()` goes on.
    """
it = np.nditer(np.array(['1', 'x', '3']), ['buffered'], [], 'f8', casting='unsafe', buffersize=1)
[str(attempt(next, it)) for _ in range(3)], it.finished, attempt(getattr, it, 'shape'), it.iternext()
""",
    """
it = np.nditer(np.array(['1', 'x', '3']), ['buffered'], [], 'f8', casting='unsafe', buffersize=1)
[attempt(it.iternext) for _ in range(3)], it.finished
""",
    """
a = np.array([['1', 'x', '3'], ['4', '5', '6']])
i, j = np.nested_iters(a, [[0], [1]], ['buffered'], op_dtypes='f8', casting='unsafe', buffersize=1)
[str(attempt(next, it)) for it in (i, j, j, j, i, j, i)], i.finished, j.finished
""",
    # Removing an axis along which the iterator goes backwards.
    """
it = np.nditer(np.arange(24).reshape(2, 3, 4)[::-1, ::-1], ['multi_index'])
it.multi_index = 1, 2, 3
it.remove_axis(1)
[(it.multi_index, x.copy()) for x in it]
""",
    # Index arrays that are parts of the array.
    "a = np.arange(9).reshape(3, 3) % 3\na[a[0], [2, 1, 0]] = a[::-1, 0]\na[..., a[1]] = 5 - a",
    # If an iterator makes the result, it gets the class of the input with the highest priority.
    """
a, b, c = np.asmatrix([[0, 1]]), np.ma.array([1, 0]), np.array([1, 0])
[np.ravel_multi_index(x, (2, 2)) for x in ((a, 1), (1, b), (a, b), (c, c), (c.view(Subclass), 1))]
""",
    """
a, b = np.asmatrix(['2024-01-01', '2024-01-06'], 'M8[D]'), np.ma.array([1, 2])
[
    np.is_busday(a),
    np.busday_offset(a, 1, 'forward'),
    np.busday_offset('2024-01-01', b),
    np.busday_count(a, '2024-02-01'),
    np.busday_count('2024-02-01', a),
    np.datetime_as_string(a),
    np.char.compare_chararrays(np.asmatrix(['a', 'b']), 'a', '==', True),
]
""",
    # Conditions that are arrays can have any dtype, whatever their class is.
    """
a = np.arange(3)
[
    a.compress(np.ma.array([0.0, 1.5, 2])),
    a.compress(np.array([0, 'a', None], object).view(Subclass)),
    a.compress(np.char.array(['a', '', 'b'])),
    attempt(lambda: a.compress([0.0, 1.5, 2])),
]
""",
    # The choices are rows of the same class, which have two dimensions in a matrix.
    "np.choose([0, 0], np.asmatrix([[2, 1], [1, 5]]))",
    "np.choose([1, 0, 1], np.arange(6).reshape(2, 3).view(Subclass))",
    # Names of flags end at a NUL character.
    "np.nditer(3, ['buffered\\0a'], [[b'readonly\\0']]).itersize",
    "np.nditer(3, ['a\\0b'])",
    "np.nditer(3, [], [['a\\0b']])",
    # The warning about time zones comes when a date is converted, which is after some of the checks.
    *(
        f"import datetime\nd = datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc)\n{code}"
        for code in ["np.r_[d:None]", "np.r_[d:d]", "np.arange(1, d)", "np.arange(None, d, d)", "np.arange(d, d, 'a')"]
    ),
    # There is a warning for each object, and one more for some kinds of indices.
    *(
        f"a = np.zeros((3, 2), 'f2')\na[{index}] = np.array(1e6, 'O')"
        for index in ["...", "[0, 1]", ":, [0]", "[0, 1], [1, 0]", "a == 0", "a == 0, None", "0"]
    ),
    # The order of errors.
    "np.arange(0).astype('m8').flat[:'a'] = np.array(7, 'm8[us]')",
    "np.zeros(3).sum(axis=(5, 'a'))",
    # Functions that go through arrays with the iterator of `arr.flat` have its limit.
    """
a = np.arange(6).reshape((2,) + (1,) * 32 + (3,))
b, words = a.astype('u1'), a.astype('O')
[
    attempt(lambda: np.sort(a)),
    attempt(lambda: np.sort(a, axis=1)),
    attempt(lambda: np.argsort(a)),
    attempt(lambda: np.partition(a, 1)),
    attempt(lambda: np.argpartition(a, 1)),
    attempt(lambda: np.lexsort((a, a))),
    attempt(lambda: np.packbits(b, axis=0)),
    attempt(lambda: np.unpackbits(b, axis=0)),
    attempt(lambda: np.dot(a, np.ones(3))),
    attempt(lambda: np.inner(np.ones(3), a)),
    attempt(lambda: words.astype('S')),
    attempt(lambda: words.__reduce__()),
    attempt(lambda: np.array(1).__setstate__((1, a.shape, np.dtype('O'), False, [1] * 6))),
    attempt(lambda: np.random.default_rng(1).permuted(a, axis=0)),
    attempt(lambda: np.zeros(a.shape, []) == np.zeros((), [])),
]
""",
    "np.zeros(3, []) == np.zeros(4, [])",
    "np.ravel_multi_index(([0, 1, -1],), -2 ** 63, mode='clip')",
    "f = np.arange(3).flat\nf[True] = Index(5, lambda: next(f))\nf.index, f[:]",
    # Where a flat iterator is while its index and the new values are converted.
    """
f = np.arange(6).flat
seen, _ = [], list(f)
see = lambda: seen.append((f.index, next(f)))
[f[Index(2, see) :], attempt(f.__setitem__, 3, Index(9, see)), attempt(f.__setitem__, [4, 5], [Index(8, see)] * 2)]
f[Index(-1, see) :] = Index(7, see)
""",
    # The axes of the index arrays are moved in the end, so that the result is a view.
    "a = np.arange(24).reshape(2, 3, 4)\nb = a[:, [2, 1]]\nb.base, a[:, [2, 1], [[1], [0], [3]]]",
    "np.delete(np.zeros((0, 1)), [], axis=1)",
    "np.arange(3).flat[[float('nan'), None]]",
    "np.choose(0, [np.array('2000', 'M8[ns]'), np.array(0, 'M8[D]'), np.array(7, 'm8[s]')])",
    "np.choose(0, [np.array('2000', 'M8[ns]'), np.array('0', 'M8[D]'), np.array(7, 'm8[s]')])",
    "np.arange(3).flat[Index(1, lambda: np.sort(3))]",
    "np.zeros((1 << 40, 1), []) != np.zeros((1, 1 << 40), [])",
    "np.zeros((2, 3)).item('a', 5, 1)",
    "np.zeros((2, 3)).item(5, 'a')",
    # Writing to results of `np.broadcast_arrays` gives one warning.
    *(
        f"a = np.broadcast_arrays(np.arange(3), np.zeros((1, 3)))[0]\n{code}"
        for code in [
            "np.place(a, [1, 0, 1], 5)",
            "a.flat = 5",
            "np.take([1, 2, 3, 4], [[0, 1, 2]], out=a, mode='clip')",
            "np.argmax(np.ones((2, 1, 3)), axis=0, out=a)",
            "np.add.at(a, 0, 1)\nnp.add.at(a, 0, 1)",
            "np.add.at(a, ([0], [0]), 1)",
        ]
    ),
    # Others.
    "np.array([(1, 2)], 'i4,i4')[0][2**40 + 5]",
    "np.zeros(2, 'i4,i4')[np.array(['f1', 'f0'])].tolist()",
    "np.putmask([1, 2], [True, False], 1)",
    "np.broadcast_to(np.int16(1), (2**62,))",
]
