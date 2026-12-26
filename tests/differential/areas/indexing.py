"""Everything that reads, writes or arranges elements by their position.

* `reading`, `writing`: ``a[i]``, ``a[i] = x`` and ``a[i] += x`` with all kinds of indices
* `long`, `huge`: the same and more with many elements
* `flat`: iterators over all elements, ``a.flat``
* `selecting`: ``take``, ``put``, ``choose``, ``compress``, ``where``, ``select``, ...
* `along_axes`: diagonals, ``take_along_axis``, ``delete``, ``insert``, ``append``, ...
* `making_indices`: ``ix_``, ``unravel_index``, ``r_``, ``mgrid``, ``tril_indices``, ...
* `references`: all of these with object arrays, and how many references are left
* `unusual`: all of these with indices, arguments and values that are objects of other classes
* `interrupted`: indices and values whose conversion changes the array that they are for
* iterators.py: ``nditer``, ``broadcast`` and arrays with unusual strides
* records.py: structured arrays, records and ``numpy.lib.recfunctions``
"""

import ast
import itertools
import math
import re
import warnings

import numpy

import values as v
from areas import iterators, records
from compare import helpers_for

DTYPES = [*v.NUMBERS, *v.OTHERS, "T", *v.STRUCTS]
NAMESPACE = {"np": numpy, **helpers_for(numpy)}


def case(rng):
    [make] = rng.choices(
        [reading, writing, long, huge, flat, selecting, along_axes, making_indices, references, unusual, interrupted, iterators.case, records.case],
        [16, 20, 8, 3, 8, 18, 12, 10, 8, 12, 6, 24, 16],
    )
    return make(rng)


def evaluate(expression, statements=""):
    """What NumPy makes of some code, or None if there is an exception."""
    namespace = dict(NAMESPACE)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            exec(statements, namespace)
            return eval(expression, namespace)
        except Exception:
            return None


def array(rng, shape, dtypes=None, layout=0.6, writeable=False):
    """An array of any dtype, though more often one of numbers."""
    dtype = rng.choice(dtypes or (v.NUMBERS if rng.random() < 0.5 else DTYPES))
    return v.array(rng, v.swapped(rng, dtype), shape, layout, writeable)


def target(rng, shape):
    """An array to write to. Few of them are read-only."""
    return subclassed(rng, array(rng, shape, writeable=rng.random() < 0.95))


def subclassed(rng, text, probability=0.08):
    """The array as it is, or rarely as an instance of a subclass."""
    return f"{text}.view(Subclass)" if rng.random() < probability else text


def value(rng, shape, dtypes=None):
    """Something to assign to the elements of an array, or a part of it, with a shape."""
    chosen = rng.random()
    if chosen < 0.25:
        return v.number(rng)
    if chosen < 0.35:
        return v.odd(rng)
    if chosen < 0.45:
        # Lists, and sometimes a wrong shape.
        shape = v.broadcastable(rng, shape) if rng.random() < 0.8 else v.shape(rng, largest=3)
        kind = rng.choice(["i4", "f8", "O", "U2"])
        return v.nested(rng, shape, lambda: v.element(rng, kind))
    if chosen < 0.5:
        shape = v.shape(rng)
    elif chosen < 0.55:
        # Leading dimensions of length 1 are allowed.
        shape = (1,) * rng.randint(1, 2) + shape
    elif chosen < 0.8:
        shape = v.broadcastable(rng, shape)
    return array(rng, shape, dtypes)


# Subscripts -------------------------------------------------------------------


def position(rng, n, wrong=0.04):
    """An integer for a dimension of length n."""
    if n == 0 or rng.random() < wrong:
        return v.integer(rng, rng.choice([n, -n - 1, n + 3, 2**31, 2**62, -(2**63), 2**63, 10**20]))
    return v.integer(rng, rng.randrange(-n, n))


def slices(rng, n):
    """A slice for a dimension of length n."""

    def bound():
        if rng.random() < 0.4:
            return ""
        if rng.random() < 0.04:
            return rng.choice(["2**63", "-2**70", "1.0", "None", "'a'", "np.array([1])"])
        return v.integer(rng, rng.randint(-n - 2, n + 2))

    if rng.random() < 0.25:
        return ":"
    step = rng.choice(["", "", "", ":", ":1", ":2", ":3", ":-1", ":-1", ":-2", ":-3", ":np.int8(2)"])
    if rng.random() < 0.03:
        step = rng.choice([":0", ":2**62", ":-2**63", ":1.5", ":None"])
    return f"{bound()}:{bound()}{step}"


def disguised(rng, text, ndim, probability=0.03):
    """An array of numbers as it is, or rarely as something else that NumPy makes an array of."""
    if rng.random() >= probability:
        return text
    kinds = ["{}.view(Subclass)", "np.ma.array({})", "memoryview({})", "{}.flat", *["np.asmatrix({})"] * (ndim <= 2)]
    return rng.choice(kinds).format(text)


# The integers that are safe to cast to `intp`, which many functions insist on.
SAFE = [dtype for dtype in v.INTEGERS if dtype != "u8"]


def positions(rng, n, shape, wrong=0.03, dtypes=v.INTEGERS, negative=True):
    """Lists or arrays of integers for a dimension of length n. Some of them may be `wrong`."""
    spread = n + 2 if rng.random() < wrong else n
    dtype = rng.choice(dtypes) if rng.random() < 0.5 else "i8"
    low = 0 if dtype[0] == "u" or not negative or rng.random() < 0.4 else -spread
    if 0 in shape or spread == 0:
        return "[]" if shape == (0,) and rng.random() < 0.7 else f"np.zeros({shape}, {dtype!r})"
    data = v.nested(rng, shape, lambda: str(rng.randrange(low, spread)))
    if rng.random() < 0.3:
        return data
    if rng.random() < 0.03:
        dtype = rng.choice(["f8", "O", "U1", "m8", "c8", "S2"])
    text = v.laid_out(rng, f"np.array({data}, {v.swapped(rng, dtype)!r})", shape, 0.4)
    return disguised(rng, text, len(shape))


def mask(rng, shape, count=None):
    """An array of booleans, maybe with a certain number of true ones."""
    size = math.prod(shape)
    if size == 0:
        return f"np.zeros({shape}, '?')"
    if count is None or count > size:
        elements = rng.choices([True, False], k=size)
    else:
        elements = [True] * count + [False] * (size - count)
        rng.shuffle(elements)
    remaining = iter(elements)
    data = v.nested(rng, shape, lambda: str(next(remaining)))
    if rng.random() < 0.25:
        return data
    return disguised(rng, v.laid_out(rng, f"np.array({data})", shape, 0.4), len(shape))


def subscript(rng, shape):
    """What is inside of the brackets of ``a[...]`` for an array with a shape."""
    # All arrays of integers have to be broadcast to one shape. The indices of the true
    # elements of a mask are one-dimensional.
    common = v.shape(rng, rng.choice([0, 1, 1, 1, 1, 2, 2, 3]), 3)
    kinds = rng.choice([
        ["integer"],
        ["integer", "slice"],
        ["integer", "slice", "slice", "ellipsis", "stop"],
        ["integer", "slice", "integers"],
        ["slice", "integers", "integers", "ellipsis"],
        ["integers", "integers", "stop"],
        ["integers", "mask", "slice"],
        ["mask"],
        ["integer", "slice", "integers", "mask", "ellipsis", "stop"],
    ])  # fmt: skip
    parts = []
    axis = 0
    while axis < len(shape):
        chosen = rng.choice(kinds)
        if chosen == "integer" and shape[axis] == 0 and rng.random() < 0.8:
            chosen = "slice"  # Every integer is out of bounds.
        if chosen == "integer":
            parts.append(position(rng, shape[axis]))
        elif chosen == "slice":
            parts.append(slices(rng, shape[axis]))
        elif chosen == "integers":
            parts.append(positions(rng, shape[axis], v.broadcastable(rng, common)))
        elif chosen == "mask":
            covered = shape[axis : axis + rng.choice([1, 1, 2, len(shape)])]
            if rng.random() < 0.04:
                covered = v.shape(rng, min(len(covered), 4))
            parts.append(mask(rng, covered, common[0] if len(common) == 1 else 1 if common else None))
            axis += len(covered) - 1
        elif chosen == "ellipsis" and "..." not in parts:
            parts.append("...")
            axis += rng.randint(0, len(shape) - axis) - 1
        elif chosen == "stop":
            break
        axis += 1
    if rng.random() < 0.15:
        parts.insert(rng.randint(0, len(parts)), "None")
    if rng.random() < 0.05:
        parts.insert(rng.randint(0, len(parts)), rng.choice(["True", "False", "np.array(True)", "np.bool(False)"]))
    if rng.random() < 0.05:
        extra = rng.choice(["0", ":", "...", "None", "[0]", "*(None,) * 63", "*(0,) * 130", v.odd(rng)])
        parts.insert(rng.randint(0, len(parts)), extra)
    if rng.random() < 0.04 and parts:
        parts[rng.randrange(len(parts))] = v.odd(rng)
    if not parts:
        return rng.choice(["()", "..."])
    text = ", ".join(parts)
    if rng.random() < 0.02 and ":" not in text:
        return f"[{text}]"
    return f"{text}," if len(parts) == 1 and rng.random() < 0.1 else text


def field_subscript(rng, dtype):
    """Names of fields, which may be wrong."""
    names = [name for name, *_ in dtype] if isinstance(dtype, list) else ["f0", "f1"]
    chosen = rng.random()
    if chosen < 0.4:
        return repr(rng.choice(names))
    if chosen < 0.8:
        return repr(rng.sample(names, rng.randint(1, len(names))))
    return rng.choice(["'nope'", "[]", "['nope']", f"[{names[0]!r}] * 2", f"[{names[0]!r}, 0]", f"{names[0]!r}, 0", "b'a'", "''"])


def shape_of(shape, index):
    """The shape of ``a[index]`` for an array with a shape. Any shape if there is an error."""
    result = evaluate(f"np.empty({shape}, '?')[{index}]")
    return () if result is None else result.shape


def indexed(rng, dtypes=DTYPES, plain=True):
    """An array of one of the dtypes and an index for it, with the shape of the result.

    There are more `plain` ones, of numbers, unless that is not wanted.
    """
    shape = v.shape(rng)
    dtype = rng.choice(v.NUMBERS if plain and rng.random() < 0.4 else dtypes)
    a = v.array(rng, v.swapped(rng, dtype), shape, writeable=rng.random() < 0.95)
    a = rng.choice([f"np.asmatrix({a})", f"{a}.view(Subclass)"]) if rng.random() < 0.08 else a
    if not isinstance(dtype, str) or "," in dtype:
        if rng.random() < 0.5:
            return a, field_subscript(rng, dtype), shape, dtype
    index = subscript(rng, shape)
    return a, index, shape_of(shape, index), dtype


def reading(rng):
    """``a[i]``: the result, and whether it is a view."""
    a, index, shape, _ = indexed(rng)
    if rng.random() < 0.05:
        # Scalars can be indexed, too.
        a = rng.choice([v.scalar(rng), "np.str_('abc')", "np.bytes_(b'xyz')", "np.datetime64('2000', 'D')"])
        index = rng.choice(["()", "...", "None", "0", "..., None", "-1", "0:2", "'a'", "[0]", "True", index])
    if rng.random() < 0.05:
        index = rng.choice(["i for i in range(0)", "len(a)", "a", "a.shape", "a.size - 1", "np.s_[1:]", "np.index_exp[..., 0]"])
        if index.startswith("i for"):
            index = "()"
    text = f"a = {a}\nb = a[{index}]\n"
    return text + rng.choice([
        "getattr(b, 'base', None) is a", "np.shares_memory(a, b)", "type(b)", "list(a)", "len(a)", "a.item(0)",
        "list(reversed(a))", f"{value(rng, shape)} in a",
    ])  # fmt: skip


def writing(rng):
    """``a[i] = x`` and ``a[i] += x``, also with values that overlap the array."""
    operator, dtypes = "=", DTYPES
    if rng.random() < 0.25:
        operator, dtypes = rng.choice([
            (rng.choice("+= -= *= //= %= <<= >>= &= |= ^=".split()), v.INTEGERS),
            (rng.choice("+= -= *= /= //= %= **=".split()), v.FLOATS),
            (rng.choice("+= -= *= /= **=".split()), v.COMPLEX),
            (rng.choice("&= |= ^= *=".split()), v.BOOL),
            (rng.choice("/= **= @= += &=".split()), DTYPES),
        ])  # fmt: skip
    a, index, shape, dtype = indexed(rng, dtypes, plain=operator == "=")
    chosen = rng.random() if operator == "=" else rng.uniform(0, 0.7)
    if chosen < 0.35:
        x = v.array(rng, dtype, v.broadcastable(rng, shape))
    elif chosen < 0.45:
        x = v.element(rng, dtype)
    elif chosen < 0.6:
        x = rng.choice([
            "a", "a[::-1]", "a.T", "a[..., ::-1]", "a[:1]", "a[1:]", "a[:-1]", "a.copy()", "a.flat", "a.real",
            f"a[{index}]", f"a[{index}][::-1]", f"a[{index}][..., ::-1]", f"np.flip(a)[{index}]", "a.ravel()[0]",
        ])  # fmt: skip
    else:
        x = value(rng, shape)
    if rng.random() < 0.06:
        a, x = f"np.arange(9, dtype={rng.choice(v.INTEGERS)!r})", "np.arange(3)"
        index = rng.choice(["a[:3]", "a[::3]", "(a[:3],)", "a[:9].reshape(3, 3) // 3, None", "a % 2 == 1", "a > 5"])
    elif rng.random() < 0.04:
        # Some of the index arrays are parts of the array.
        a = f"np.arange(9, dtype={rng.choice(v.INTEGERS)!r}).reshape(3, 3) % 3"
        index = rng.choice(["a[0], [0, 1, 2]", "[2, 1, 0], a[:, 1]", "a[1], ::-1", "a[0], a[1]", "[[0, 1, 2]], a", "..., a[1]", "a[1]"])
        x = rng.choice([x, "a[::-1]", "a[:, 0]", "7 - a", "[5, 6, 7]"])
    if rng.random() < 0.004:
        return f"a = {a}\ndel a[{index}]"
    if operator in ("*=", "**=") and "asmatrix" in a and "None" in index:
        # When NumPy converts matrices with three dimensions for `np.dot`, it writes behind them.
        operator = "+="
    return f"a = {a}\na[{index}] {operator} {x}"


# Long arrays -------------------------------------------------------------------


def long_array(rng, dtypes, shape):
    """An array in which a few elements come again and again."""
    dtype = v.swapped(rng, rng.choice(dtypes))
    few = v.array(rng, dtype, (rng.choice([2, 5, 11, 23]),), 0)
    return v.laid_out(rng, f"np.resize({few}, {shape})", shape, 0.5, dtype != "T", True)


def long(rng):
    """Arrays that are longer than the vectors, blocks and buffers of all kinds of loops."""
    n = rng.choice([17, 64, 129, 300, 1025, 9000, *(rng.randint(10, 700) for _ in range(6))])
    axis = rng.choice([0, 0, 0, 1])
    shape = (2, n) if axis else rng.choice([(n,), (n,), (n, 2)])
    dtypes = rng.choice([v.NUMBERS, v.NUMBERS, v.NUMBERS, v.OTHERS, ["T"], v.STRUCTS])
    count = rng.choice([n, rng.randint(1, n)])
    step = rng.choice([1, 7, 37, 1009])
    spots = f"np.arange({count}) * {step} % {n}{rng.choice(['', '', f' - {n}'])}"
    if rng.random() < 0.3:
        spots = f"({spots}).astype({v.swapped(rng, rng.choice(['i4', 'i8', 'f8', 'O', 'i2']))!r})"
    condition = f"np.arange({n}) * {step} % {rng.choice([2, 3, 64, 1000])} < {rng.choice([1, 2, 60])}"
    before = ":, " * axis
    some = rng.choice([spots, condition, f"::{rng.choice([-1, 2, -3])}", f"{rng.randint(0, n)}:"])
    values = long_array(rng, dtypes if rng.random() < 0.5 else [*v.NUMBERS, *v.OTHERS, "T"], shape)
    x = rng.choice(["b", "b", f"b[{before}{some}]", f"b[{before}{some}]", f"b[{before}{some}]", f"a[{before}{some}]", v.number(rng)])
    text = f"a = {long_array(rng, dtypes, shape)}\nb = {values}\n"
    return text + rng.choice([
        f"a[{before}{some}]",
        f"a[{before}{some}] = {x}",
        f"a[{before}{some}] = {x}",
        f"a[{before}{some}] = {x}",
        f"a[{before}{condition}, {'0' if len(shape) == 2 and not axis else '...'}] = {x}",
        f"a.take({spots}, {axis}{rng.choice(['', ', mode=' + repr('clip')])})",
        f"a.put({spots}, {x})",
        f"a.compress({condition}, {axis})",
        f"a.repeat({rng.choice(['2', f'np.arange({n}) % 3'])}, {axis})",
        f"np.place(a, a == a[0], {x})" if len(shape) == 1 else "a.nonzero()",
        f"np.putmask(a, b == a[..., :1], {x})",
        f"np.copyto(a, b, 'unsafe', {condition if axis or len(shape) == 1 else 'True'})",
        "np.nonzero(a), np.count_nonzero(a), np.flatnonzero(a)",
        f"np.nonzero({condition})",
        f"np.where({condition if axis or len(shape) == 1 else 'a == b'}, a, b)",
        f"np.where({condition if axis or len(shape) == 1 else 'a == b'}, a, {v.number(rng)})",
        f"np.choose({condition if axis or len(shape) == 1 else 'np.arange(2)'}, [a, b])",
        f"a.flat[{some if len(shape) == 1 else spots}]",
        f"a.flat[{some if len(shape) == 1 else spots}] = {x}",
        f"a.flat = {x}",
        f"np.delete(a, {some if ':' not in some else 'np.s_[' + some + ']'}, {axis})",
        f"np.insert(a, {rng.choice([spots, str(rng.randint(-n, n))])}, {v.number(rng)}, {axis})",
        f"np.take_along_axis(a, np.argsort(b, {axis}, 'stable'), {axis})",
        f"np.trim_zeros(a{'' if len(shape) == 1 else '[0]'})",
        f"[x.copy() for x in np.nditer(a, ['buffered', 'external_loop', 'refs_ok']{v.keywords(rng, buffersize=(0.5, str(rng.choice([10, 100, 1000]))), order=(0.3, repr('F')))})]",
        f"with np.nditer([a, b], ['buffered', 'external_loop', 'refs_ok'], [['readonly'], ['readwrite']], [a.dtype, a.dtype], casting='unsafe') as it:\n    for _x, _y in it:\n        _y[...] = _x[::-1]",
    ])  # fmt: skip


def huge(rng):
    """Arrays with more elements than a number of 32 bits can count. They share a few bytes."""
    n = rng.choice([2**31, 2**31 + 5, 2**32 + 1, 2**40, 2**59])
    dtype = rng.choice(["i1", "?", "i2", "f4", "S3", "f8"])

    def row():
        k = rng.randint(0, 3)
        return rng.choice([k, n - 1 - k, k - n, -1 - k, n // 2 + k, 2**31 + k, n + k, -n - k])

    def rows():
        i, k = row(), rng.randint(1, 3)
        return rng.choice([
            f"{i}:{i + k}", f"{i + k}:{i}:-1", f"-{k}:", f":{k}", f"{n - k}:{n + k}", f"::{n // k}", f"::-{n // k}",
            f"{i}::{n // 2}",
        ])  # fmt: skip

    def step():
        i, k = 3 * row() + rng.randint(0, 2), rng.randint(-1, 3)
        return rng.choice([
            f"_a[{row()}]", f"_a[{row()}, {k}]", f"_a[{rows()}]", f"_a[{rows()}]", f"_a[{rows()}, ::-1]", f"_a[{rows()}, [0, {k}]]",
            f"_a[[{row()}, {row()}]]", f"_a[[{row()}], {k}]", f"_a[None, {row()}, None]", f"_a.T[..., {rows()}]", f"_a.flat[{i}]",
            f"_a.flat[[{i}, 0]]", f"_a.flat[{3 * n - k}:]", f"_a.item({i})", f"_a.item({row()}, {k})", f"_a.diagonal({row()})",
            f"np.diagonal(_a.T, {row()})", "(_a.size, _a.nbytes, _a.strides, _a[:, 1].shape)", f"np.unravel_index({i}, _a.shape)",
            f"np.ravel_multi_index(({row()}, {k}), _a.shape)", f"[setattr(it, 'iterindex', {i}), it.multi_index, it[0].copy()]",
            f"[setattr(it, 'multi_index', ({row()}, {k})), it.iterindex, next(it) and it[0].copy()]", "(it.itersize, it.iterrange)",
            f"[setattr(r, 'iterrange', ({i}, {i + k})), [x.copy() for x in r]]", "[next(b), b.index, b.size]",
            f"[setattr(outer, 'iterindex', {row()}), [x.copy() for x in inner]]",
            # The shape (n, n) is too large for most of n.
            "np.broadcast(_a[:, :1], _a[:, 0]).size", f"np.broadcast_to(_a, ({n}, {n}, 3)).shape", "_a[_i, _i[:, None]]",
            "np.nested_iters([_a[:, :1], _a[None, :, 0]], [[0, 1], []], ['multi_index'])[0].itersize",
            f"np.nditer([_a[:, :1], _a[:, 0]], ['zerosize_ok'{buffers}]).itersize",
            f"np.ravel_multi_index((0, {row()}), ({n}, {n}))", f"np.unravel_index({i}, ({n}, {n}))",
        ])  # fmt: skip

    buffers = rng.choice(["", ", 'buffered'", ", 'buffered', 'external_loop'"])
    return (
        f"_a = np.broadcast_to(np.arange(3).astype({dtype!r}), ({n}, 3))\n"
        f"_i = np.broadcast_to(0, {n})\n"
        f"b = np.broadcast(_a, 1)\n"
        f"it = np.nditer(_a, ['multi_index'], order={rng.choice('CFK')!r})\n"
        f"r = np.nditer(_a, ['ranged'{buffers}], order={rng.choice('CK')!r})\n"
        f"outer, inner = np.nested_iters(_a, [[0], [1]])\n"
        f"[{', '.join(f'attempt(lambda: {step()})' for _ in range(3))}]"
    )


# Flat iterators ----------------------------------------------------------------


def flat_subscript(rng, size):
    """An index for ``a.flat``. Only single ones are allowed."""
    return rng.choice([
        lambda: position(rng, size, 0.1),
        lambda: slices(rng, size),
        lambda: slices(rng, size),
        lambda: positions(rng, size, v.shape(rng, rng.choice([0, 1, 1, 2])), 0.1),
        lambda: mask(rng, (size,)),
        lambda: rng.choice(["...", "()", "None", "True", "False", "1.0", "'a'", "0, 1", "0,", "[1.5]", "[True]"]),
        lambda: rng.choice(["np.array(True)", "np.array([1.0])", "[[0], [1]]", "[0, 1.0]", "(..., 0)", "(None, 0)"]),
        lambda: v.odd(rng),
    ])()  # fmt: skip


def flat(rng):
    """Calls of everything that ``a.flat`` has, one after the other."""
    shape = v.shape(rng)
    size = math.prod(shape)
    a = target(rng, shape)

    def step():
        item = flat_subscript(rng, size)
        x = value(rng, (rng.choice([1, 2, 3, size]),))
        return rng.choice([
            "attempt(next, f)", "attempt(next, f)", "attempt(lambda: (f.index, f.coords))",
            f"attempt(lambda: f[{item}])", f"attempt(lambda: f[{item}])",
            f"attempt(f.__setitem__, np.s_[{item}], {x})", f"attempt(f.__setitem__, np.s_[{item}], {x})",
            "len(f)", "f.base is a", "f.__array__()", f"attempt(f.__array__, {v.dtype(rng)})", "f.copy()",
            f"attempt(lambda: f {rng.choice(['==', '!=', '<', '>=', '<', '>'])} {value(rng, (size,))})",
            "np.array(f)", "[x for x, _ in zip(f, range(3))]", "attempt(f.__delitem__, 0)", "a.flat[:]",
            f"attempt(setattr, a, 'flat', {x})", "f.__iter__() is f", "attempt(sorted, a.flat)",
            "attempt(hash, f)", "attempt(setattr, f, 'index', 0)", "attempt(f.__array__, np.dtype('f4'), copy=False)"
        ])  # fmt: skip

    steps = ", ".join(step() for _ in range(rng.randint(1, 5)))
    if rng.random() < 0.2:
        return f"a = {a}\nlist(a.flat)"
    return f"a = {a}\nf = a.flat\n[{steps}]"


# Functions that select ---------------------------------------------------------

# What to do about indices that are out of bounds. There are no other integers here: they set
# an exception, but NumPy goes on with them, and anything can happen.
WRAPPING = ["'wrap'", "'w'", "'WRAP'", "1", "b'wrap'"]
MODES = ["'raise'", "'clip'", "'wrap'"]
OTHER_MODES = [*WRAPPING, "'r'", "'CLIP'", "0", "2", "None", "'x'"]


def mode(rng):
    return rng.choice(MODES if rng.random() < 0.85 else OTHER_MODES)


def indices_and_mode(rng, n, shape):
    """Arguments of `take` and `put` for a dimension of length n."""
    how = mode(rng) if rng.random() < 0.5 else ""
    if n == 0 and how in WRAPPING:
        # NumPy tries to do that forever if the result is empty.
        how = "'clip'"
    if rng.random() < 0.9:
        indices = positions(rng, n, shape, 0.4 if how else 0.1, SAFE)
    elif how in WRAPPING:
        # NumPy goes around the array step by step, which takes forever for large ones.
        indices = rng.choice(["7", "[-8, 9]", "[[3], [-3]]", "1.5", "np.array(5)", "[]", "'a'"])
    else:
        indices = rng.choice([position(rng, n), v.array(rng, rng.choice(v.NUMBERS), (2,)), v.odd(rng)])
    return indices, f", mode={how}" if how else ""


def with_out(rng, statements, call, probability=0.25, layout=0.6, like=None):
    """Code with a call, which maybe gets an output array.

    The result is like that of another expression if NumPy must not see the call before.
    """
    if rng.random() >= probability:
        return statements + call
    result = numpy.asarray(evaluate(like or call, statements))
    chosen = rng.random()
    shape = result.shape if chosen > 0.08 else v.shape(rng)
    dtype = result.dtype.char if result.dtype.kind in "bO" else result.dtype.str
    if chosen > 0.7 or result.dtype.kind in "VT":
        dtype = rng.choice(DTYPES)
    if chosen > 0.95 and "a = " in statements:
        out = rng.choice(["a", "a[::-1]", "a.T", "a[:1]"])
    else:
        out = v.array(rng, dtype, shape, layout, writeable=rng.random() < 0.95)
    return f"{statements}out = {v.maybe_odd(rng, out, 0.02)}\n{call[:-1]}, out=out)"


def length_along(shape, axis):
    """The length of the dimension that an argument ``axis`` is about."""
    if axis == "None" or not shape:
        return math.prod(shape)
    return shape[int(axis) % len(shape)] if axis.lstrip("-").isdigit() else 2


def take(rng):
    shape = v.shape(rng)
    axis = v.axis(rng, len(shape), none=0.35, several=0.02)
    n = length_along(shape, axis)
    if n == 0 and rng.random() < 0.8:
        shape, axis, n = (3, 2), "0", 3
    indices, how = indices_and_mode(rng, n, v.shape(rng, rng.choice([0, 1, 1, 2]), 3))
    arguments = f"{indices}{v.keywords(rng, axis=(0.8, axis))}{how})"
    statements = f"a = {subclassed(rng, array(rng, shape))}\n"
    return with_out(rng, statements, rng.choice(["a.take(", "np.take(a, "]) + arguments)


def put(rng):
    shape = v.shape(rng)
    size = math.prod(shape)
    if size == 0 and rng.random() < 0.8:
        shape, size = (2, 2), 4
    count = rng.choice([1, 2, 3, 5])
    indices, how = indices_and_mode(rng, size, (count,))
    arguments = f"{indices}, {value(rng, (rng.choice([1, 2, count]),))}{how})"
    a = target(rng, shape)
    if rng.random() < 0.03:
        return f"np.put({v.odd(rng)}, {arguments}"
    return f"a = {a}\n{rng.choice(['a.put(', 'np.put(a, '])}{arguments}"


def matching(rng, shapes):
    """Arrays with dtypes that mostly have a common one."""
    dtypes = rng.choice([v.NUMBERS, v.NUMBERS, v.INTEGERS, [rng.choice(DTYPES)], [rng.choice(DTYPES)], ["S3", "U2", "i4", "T"], DTYPES])
    return [array(rng, shape, dtypes) for shape in shapes]


def choose(rng):
    shape = v.shape(rng)
    count = rng.choice([1, 2, 2, 3, 3, 4])
    choices = matching(rng, [v.broadcastable(rng, shape) for _ in range(count)])
    if rng.random() < 0.15:
        choices = [v.number(rng) for _ in range(count)]
    choices = f"[{', '.join(choices)}]"
    if rng.random() < 0.1:
        choices = array(rng, (count, *shape)) if rng.random() < 0.95 else rng.choice(["[]", v.odd(rng)])
    how = mode(rng) if rng.random() < 0.5 else ""
    selector = positions(rng, count, v.broadcastable(rng, shape), 0.4 if how else 0.05, SAFE, negative=bool(how))
    keywords = f", mode={how}" if how else ""
    call = f"np.array({selector}).choose({choices}{keywords})" if rng.random() < 0.3 else f"np.choose({selector}, {choices}{keywords})"
    # Without errors for indices, NumPy writes to other places if the output has gaps.
    return with_out(rng, "", call, layout=0 if how else 0.6)


def compress(rng):
    shape = v.shape(rng)
    axis = v.axis(rng, len(shape), none=0.35, several=0.02)
    n = math.prod(shape) if axis == "None" or not shape else shape[0]
    condition = mask(rng, (rng.choice([n, n, max(n - 1, 0), n + 1, 2]),))
    if rng.random() < 0.15:
        condition = rng.choice([array(rng, (n,)), v.odd(rng), "[0, 1, 2]", "[]", mask(rng, (2, 2))])
    keywords = v.keywords(rng, axis=(0.8, axis))
    statements = f"a = {subclassed(rng, array(rng, shape))}\n"
    call = f"a.compress({condition}{keywords})" if rng.random() < 0.5 else f"np.compress({condition}, a{keywords})"
    return with_out(rng, statements, call)


def place(rng):
    """``place``, ``putmask``, ``extract`` and ``copyto`` with a mask."""
    shape = v.shape(rng)
    condition = mask(rng, shape if rng.random() < 0.92 else v.shape(rng))
    if rng.random() < 0.15:
        condition = array(rng, shape)
    x = value(rng, (rng.choice([1, 2, 3, 5]),) if rng.random() < 0.8 else shape)
    first, reverse, shorter = ("[:1]", "[::-1]", "[1:]") if shape else ("", "", "")
    statements = f"a = {target(rng, shape)}\n"
    return statements + rng.choice([
        f"np.place(a, {condition}, {x})",
        f"np.putmask(a, {condition}, {x})",
        f"np.extract({condition}, a)",
        f"np.copyto(a, {x}, where={condition}{v.keywords(rng, casting=(0.5, repr('unsafe')))})",
        f"np.place(a, {condition}, a{first})",
        f"np.putmask(a, {condition}, a{reverse})",
        f"np.putmask(a{shorter}, {mask(rng, (max(shape[0] - 1, 0), *shape[1:]) if shape else ())}, a)",
        f"np.{rng.choice(['place', 'putmask', 'copyto'])}({v.odd(rng) if rng.random() < 0.2 else 'a'}, {condition}, {x})",
    ])  # fmt: skip


def where(rng):
    shape = v.shape(rng)
    condition = mask(rng, v.broadcastable(rng, shape))
    if rng.random() < 0.25:
        condition = array(rng, v.broadcastable(rng, shape))
    if rng.random() < 0.25:
        return f"np.where({v.maybe_odd(rng, condition)})"
    x, y = matching(rng, [v.broadcastable(rng, shape) for _ in range(2)])
    if rng.random() < 0.25:
        x = v.number(rng)
    if rng.random() < 0.02:
        return f"np.where({condition}, {x})"
    return f"np.where({v.maybe_odd(rng, condition)}, {v.maybe_odd(rng, x)}, {v.maybe_odd(rng, y)})"


def select(rng):
    shape = v.shape(rng)
    count = rng.choice([1, 2, 2, 3])
    conditions = [mask(rng, v.broadcastable(rng, shape)) for _ in range(count)]
    choices = [v.maybe_odd(rng, array(rng, v.broadcastable(rng, shape), v.NUMBERS)) for _ in range(count)]
    if rng.random() < 0.1:
        choices = choices[1:]
    if rng.random() < 0.1:
        conditions[0] = array(rng, shape)
    default = v.keywords(rng, default=(0.4, v.odd(rng) if rng.random() < 0.1 else v.number(rng)))
    return f"np.select([{', '.join(conditions)}], [{', '.join(choices)}]{default})"


def piecewise(rng):
    shape = v.shape(rng)
    count = rng.choice([1, 1, 2, 3])
    conditions = [mask(rng, shape) for _ in range(count)]
    more = rng.choice(["", "", "", ", 1, 2", ", k=3"])
    functions = ["lambda x, *y, **z: x * len(y) + len(z)", "lambda x, *y, k=1, **z: x * k"]
    if not more or rng.random() < 0.05:
        functions += ["lambda x: -x", "lambda x: x + 1", "lambda x: x[::-1]", "np.sqrt", "len"]
    n = count + (rng.choice([0, 1]) if rng.random() < 0.95 else 2)
    chosen = [rng.choice(functions) if rng.random() < 0.6 else v.number(rng) for _ in range(n)]
    conditions = conditions[0] if count == 1 and rng.random() < 0.5 else f"[{', '.join(conditions)}]"
    return f"np.piecewise({subclassed(rng, array(rng, shape, v.NUMBERS))}, {v.maybe_odd(rng, conditions)}, [{', '.join(chosen)}]{more})"


def repeat(rng):
    shape = v.shape(rng)
    axis = v.axis(rng, len(shape), none=0.35, several=0.02)
    n = length_along(shape, axis)
    repeats = str(rng.randint(0, 3))
    if rng.random() < 0.6:
        count = rng.choice([n, n, n, n, 1, 1, 2])
        dtype = rng.choice(SAFE) if rng.random() < 0.95 else rng.choice(["u8", "f8"])
        repeats = v.laid_out(rng, f"np.array({[rng.randint(0, 3) for _ in range(count)]}, {dtype!r})", (count,), 0.3)
    elif rng.random() < 0.15:
        repeats = rng.choice(["-1", "[1, -1]", "2.0", "[[1]]", v.odd(rng)])
    keywords = v.keywords(rng, axis=(0.8, axis))
    return f"a = {subclassed(rng, array(rng, shape))}\n{rng.choice(['a.repeat(', 'np.repeat(a, '])}{repeats}{keywords})"


def nonzero(rng):
    a = subclassed(rng, array(rng, v.shape(rng)))
    if rng.random() < 0.3:
        a = mask(rng, v.shape(rng))
    name = rng.choice(["nonzero", "argwhere", "flatnonzero", "count_nonzero"])
    if name == "nonzero" and rng.random() < 0.5:
        return f"np.asarray({a}).nonzero()"
    if name == "count_nonzero":
        return f"a = {a}\nnp.count_nonzero(a{v.keywords(rng, axis=(0.6, v.axis(rng, 2)), keepdims=(0.3, 'True'))})"
    return f"np.{name}({a})"


def item(rng):
    """``a.item(...)``, which returns Python objects."""
    shape = v.shape(rng)
    a = array(rng, shape)
    size = math.prod(shape)
    chosen = rng.random()
    if chosen < 0.2:
        arguments = ""
        if rng.random() < 0.8:
            a = array(rng, (1,) * rng.randint(0, 3))
    elif chosen < 0.5:
        arguments = position(rng, size)
    else:
        arguments = ", ".join(position(rng, n) for n in shape)
        if chosen > 0.8:
            arguments = f"({arguments},)" if arguments else "()"
    if rng.random() < 0.05:
        arguments = rng.choice([v.odd(rng), "0, 0, 0, 0, 0", "*(0,) * 65", "(0,), 0", "None"])
    return f"{a}.item({arguments})"


SELECTING = [take, take, put, put, choose, compress, place, place, where, where, select, piecewise, repeat, nonzero, item]


def selecting(rng):
    return rng.choice(SELECTING)(rng)


# Along axes --------------------------------------------------------------------


def two_axes(rng, ndim):
    """Different axes, most of the time."""
    if ndim < 2 or rng.random() < 0.03:
        return v.axis(rng, ndim, 0.02, 0), v.axis(rng, ndim, 0.02, 0)
    return tuple(str(a - rng.choice([0, ndim])) for a in rng.sample(range(ndim), 2))


def diagonal(rng):
    ndim = rng.choice([2, 2, 3, 3, 4]) if rng.random() < 0.95 else rng.choice([0, 1])
    a = subclassed(rng, array(rng, v.shape(rng, ndim)))
    first, second = two_axes(rng, ndim)
    offset = v.maybe_odd(rng, v.integer(rng, rng.randint(-4, 4)))
    keywords = v.keywords(rng, offset=(0.6, offset))
    if rng.random() < 0.6:
        keywords += f", axis1={first}, axis2={second}"
    elif rng.random() < 0.1:
        keywords += v.keywords(rng, axis1=(0.5, first), axis2=(0.5, second))
    chosen = rng.random()
    if chosen < 0.3:
        return f"a = {a}\na.diagonal({keywords[2:]})"
    if chosen < 0.6:
        return f"a = {a}\nb = np.diagonal(a{keywords})\nb.base is a, b"
    if chosen < 0.7:
        statements = f"a = {array(rng, v.shape(rng, ndim), v.NUMBERS)}\n"
        # Ufuncs use the loop of an earlier call with the same dtypes again, even if `out` would
        # not allow that otherwise.
        like = f"np.empty(np.diagonal(a{keywords}).shape[:-1], a.dtype)"
        keywords += v.keywords(rng, dtype=(0.3, v.dtype(rng)))
        return with_out(rng, statements, f"np.trace(a{keywords})", like=like)
    k = v.keywords(rng, k=(0.6, offset))
    name = rng.choice(["diag", "diag", "diagflat"])
    ndim = rng.choice([1, 2]) if name == "diag" and rng.random() < 0.93 else rng.randint(0, 3)
    return f"np.{name}({subclassed(rng, array(rng, v.shape(rng, ndim)))}{k})"


def fill_diagonal(rng):
    ndim = rng.choice([2, 2, 2, 3, 4]) if rng.random() < 0.95 else 1
    shape = v.shape(rng, ndim, 5) if ndim < 3 or rng.random() < 0.1 else (rng.randint(0, 3),) * ndim
    a = target(rng, shape)
    x = value(rng, (rng.choice([1, 2, 3, 4]),))
    return f"a = {a}\nnp.fill_diagonal(a, {x}{v.keywords(rng, wrap=(0.4, rng.choice(['True', 'False'])))})"


def along_axis(rng):
    """``take_along_axis`` and ``put_along_axis``."""
    shape = v.shape(rng, rng.choice([1, 1, 2, 2, 3]))
    axis = rng.randrange(len(shape))
    chosen = list(shape)
    chosen[axis] = rng.choice([0, 1, 2, 3])
    chosen = tuple(1 if i != axis and rng.random() < 0.2 else n for i, n in enumerate(chosen))
    indices = positions(rng, shape[axis], chosen, 0.1)
    text = v.maybe_odd(rng, str(axis - rng.choice([0, len(shape)])))
    if rng.random() < 0.15:
        text = "None"
        indices = positions(rng, math.prod(shape), (rng.randint(0, 4),), 0.1)
    if not indices.startswith("np.") and rng.random() < 0.8:
        indices = f"np.array({indices}, int)"
    a = f"a = {target(rng, shape)}\n"
    if rng.random() < 0.5:
        return f"{a}np.take_along_axis(a, {indices}{v.keywords(rng, axis=(0.9, text))})"
    return f"{a}np.put_along_axis(a, {indices}, {value(rng, chosen)}, axis={text})"


def deletion(rng):
    """``delete`` and ``insert``, which accept the same kinds of indices."""
    shape = v.shape(rng)
    axis = v.axis(rng, len(shape), none=0.3, several=0.02)
    n = length_along(shape, axis)
    count = rng.choice([0, 1, 1, 2, 3])
    index = rng.choice([
        lambda: position(rng, n + 1, 0.1),
        lambda: f"np.s_[{slices(rng, n)}]",
        lambda: positions(rng, n, (count,), 0.1),
        lambda: mask(rng, (n if rng.random() < 0.8 else n + 1,)),
        lambda: rng.choice([v.odd(rng), "np.array([[0]])", "[1.0]", "True", "[]"]),
    ])()  # fmt: skip
    a = f"a = {subclassed(rng, array(rng, shape))}\n"
    keywords = v.keywords(rng, axis=(0.8, axis))
    if rng.random() < 0.5:
        return f"{a}np.delete(a, {index}{keywords})"
    inserted = list(shape)
    if axis.lstrip("-").isdigit() and shape:
        inserted[int(axis) % len(shape)] = rng.choice([1, count])
    return f"{a}np.insert(a, {index}, {value(rng, tuple(inserted) if axis != 'None' else (count,))}{keywords})"


def append(rng):
    shape = v.shape(rng)
    axis = v.axis(rng, len(shape), none=0.3, several=0.02)
    other = list(shape)
    if axis.lstrip("-").isdigit() and shape:
        other[int(axis) % len(shape)] = rng.randint(0, 3)
    a, b = matching(rng, [shape, tuple(other)])
    if rng.random() < 0.2:
        b = value(rng, tuple(other))
    return f"np.append({a}, {b}{v.keywords(rng, axis=(0.8, axis))})"


def trim_zeros(rng):
    shape = v.shape(rng, rng.choice([1, 1, 1, 2, 3, 0]))
    kind = rng.choice([*v.NUMBERS, "O", "U1", "S1", "m8[s]", "T"])
    elements = ["0", "0", "0", "1", "2"] if kind not in ("U1", "S1", "T") else ["''", "''", "'a'"]
    data = v.nested(rng, shape, lambda: rng.choice(elements))
    filt = data if rng.random() < 0.3 else f"np.array({data}, {kind!r})"
    trim = rng.choice(["'fb'", "'f'", "'b'", "'B'", "'bf'", "''"]) if rng.random() < 0.95 else rng.choice(["'x'", "None"])
    return f"np.trim_zeros({filt}{v.keywords(rng, trim=(0.5, trim), axis=(0.4, v.axis(rng, len(shape))))})"


def triangle(rng):
    """``tril`` and ``triu`` of arrays."""
    ndim = rng.choice([2, 2, 2, 3]) if rng.random() < 0.95 else rng.choice([0, 1])
    a = subclassed(rng, array(rng, v.shape(rng, ndim)))
    k = v.keywords(rng, k=(0.6, v.maybe_odd(rng, v.integer(rng, rng.randint(-4, 4)))))
    return f"np.{rng.choice(['tril', 'triu'])}({a}{k})"


ALONG_AXES = [diagonal, diagonal, fill_diagonal, along_axis, along_axis, deletion, deletion, deletion, append, trim_zeros, triangle]


def along_axes(rng):
    return rng.choice(ALONG_AXES)(rng)


# Functions that make indices ---------------------------------------------------


def multi_index(rng):
    """``ravel_multi_index`` and ``unravel_index``."""
    dims = v.shape(rng, rng.choice([1, 2, 2, 3, 3]) if rng.random() < 0.96 else 0, 5)
    if rng.random() < 0.9:
        dims = tuple(max(n, 1) for n in dims)  # There is no index into an empty array.
    if rng.random() < 0.05 and dims:
        # The numbers of all elements may be too large for an integer.
        dims = tuple(rng.choice([n, 2**20, 2**31, 2**40, 2**62]) for n in dims)
    shape = v.shape(rng, rng.choice([0, 1, 1, 2]), 3)
    order = rng.choice(["'C'", "'F'"] if rng.random() < 0.95 else ["'A'", "'K'", "None", "'x'", "0"])
    if rng.random() < 0.5:
        indices = v.maybe_odd(rng, positions(rng, math.prod(dims), shape, 0.1, negative=rng.random() < 0.1))
        dims = rng.choice([str(dims), str(list(dims)), v.maybe_odd(rng, str(dims), 0.1)])
        name = rng.choice(["", "", "shape="]) if rng.random() < 0.98 else "dims="
        return f"np.unravel_index({indices}, {name}{dims}{v.keywords(rng, order=(0.5, order))})"
    modes = mode(rng) if rng.random() < 0.5 else ""
    indices = [positions(rng, n, v.broadcastable(rng, shape), 0.4 if modes else 0.05, negative=bool(modes)) for n in dims]
    if rng.random() < 0.05:
        indices.append("0")
    indices = f"({', '.join(indices)},)" if indices else "()"
    if rng.random() < 0.2:
        indices = rng.choice([positions(rng, min(dims, default=0), (len(dims), *shape), 0.1, negative=False), f"[{indices[1:-1]}]", v.odd(rng)])
    if modes and rng.random() < 0.3:
        modes = f"[{', '.join(mode(rng) for _ in range(len(dims) if rng.random() < 0.9 else 1))}]"
    how = f", mode={modes}" if modes else ""
    return f"np.ravel_multi_index({indices}, {v.maybe_odd(rng, str(dims))}{how}{v.keywords(rng, order=(0.4, order))})"


def concatenator(rng):
    """``r_`` and ``c_``. The first part can be a text that says how to concatenate."""
    ndim = rng.choice([1, 1, 1, 2, 3])
    shape = v.shape(rng, ndim, 3)
    count = rng.choice([1, 2, 2, 3])
    parts = matching(rng, [shape] * count)
    for i in range(count):
        if ndim == 1 and rng.random() < 0.5:
            parts[i] = grid_slice(rng) if rng.random() < 0.6 else v.number(rng)
        elif rng.random() < 0.06:
            parts[i] = rng.choice([array(rng, v.shape(rng)), "'a'", "'0'", v.odd(rng)])
    if rng.random() < 0.4:
        axis = rng.randint(-ndim, ndim - 1)
        more = rng.randint(ndim, 3)
        parts.insert(0, repr(rng.choice(["r", "c", f"{axis}", f"{axis}", f"{axis},{more}", f"{axis},{more},{rng.randint(-1, 1)}"])))
    elif rng.random() < 0.03:
        parts.insert(0, rng.choice(["'0,'", "'x'", "'0,2,1,3'", "'3'", "b'r'"]))
    return f"np.{rng.choice('rrc')}_[{', '.join(parts)}]"


def grid_slice(rng):
    """A slice for ``mgrid``, where an imaginary step is the number of points."""
    numbers = ["0", "1", "2", "5", "-3", "0.5", "2.5", "np.float32(3)", "np.int8(4)", "1e3", "", ""]
    steps = ["", "", ":1", ":2", ":-1", ":0.5", ":3j", ":1j", ":5j", ":0j", ":np.complex64(4j)", ":2.5j", ":np.float32(0.1)"]
    if rng.random() < 0.04:
        steps = [":0", ":'a'", ":None", ":[1]", ":np.nan"]
    stop = rng.choice(numbers[:-2] if rng.random() < 0.98 else numbers)
    return f"{rng.choice(numbers)}:{stop}{rng.choice(steps)}"


def grid(rng):
    """``mgrid``, ``ogrid`` and ``indices``"""
    if rng.random() < 0.6:
        parts = [grid_slice(rng) for _ in range(rng.choice([1, 1, 2, 2, 3]))]
        return f"np.{rng.choice(['mgrid', 'ogrid'])}[{', '.join(parts)}{rng.choice(['', '', ','])}]"
    dtype = rng.choice([v.dtype(rng), "int", "'O'", "'m8[s]'"])
    dims = v.maybe_odd(rng, str(v.shape(rng, rng.choice([0, 1, 2, 2, 3]), 3)))
    return f"np.indices({dims}{v.keywords(rng, dtype=(0.4, dtype), sparse=(0.4, rng.choice(['True', 'False'])))})"


def triangle_indices(rng):
    """``tri`` and the functions whose names end with ``_indices`` or ``_from``."""
    n = v.maybe_odd(rng, v.integer(rng, rng.randint(0, 5) if rng.random() < 0.95 else -1))
    k = v.maybe_odd(rng, v.integer(rng, rng.randint(-4, 4)))
    m = v.maybe_odd(rng, v.integer(rng, rng.randint(0, 5)))
    square = (rng.randint(0, 4),) * 2 if rng.random() < 0.95 else v.shape(rng, rng.choice([1, 2, 3]))
    a = array(rng, square)
    cube = array(rng, (rng.randint(0, 3),) * rng.choice([2, 3]) if rng.random() < 0.95 else v.shape(rng))
    which = rng.choice(["tril", "triu"])
    return rng.choice([
        f"np.tri({n}{v.keywords(rng, M=(0.5, m), k=(0.5, k), dtype=(0.4, v.dtype(rng, DTYPES)))})",
        f"np.{which}_indices({n}{v.keywords(rng, k=(0.5, k), m=(0.5, m))})",
        f"np.{which}_indices_from({a}{v.keywords(rng, k=(0.5, k))})",
        f"np.diag_indices({n}{v.keywords(rng, ndim=(0.5, m))})",
        f"np.diag_indices_from({cube})",
        f"np.mask_indices({n}, np.{which}{v.keywords(rng, k=(0.5, k))})",
        f"a = {a}\na[np.{which}_indices_from(a)] = {v.number(rng)}",
        f"a = {cube}\na[np.diag_indices(len(a), a.ndim)]",
    ])  # fmt: skip


def open_mesh(rng):
    """``ix_``, and an array with this index."""
    shape = v.shape(rng, rng.choice([1, 2, 2, 3]))
    parts = [mask(rng, (n,)) if rng.random() < 0.3 else positions(rng, n, (rng.randint(0, 3),)) for n in shape]
    text = f"np.ix_({', '.join(v.maybe_odd(rng, part) for part in parts)})"
    if rng.random() < 0.5:
        return text
    a = array(rng, shape)
    return rng.choice([f"a = {a}\na[{text}]", f"a = {a}\na[{text}] = {value(rng, ())}"])


def enumerating(rng):
    """``ndindex`` and ``ndenumerate``, and what ``s_`` and ``index_exp`` make of indices."""
    shape = v.shape(rng, None, 3)
    lengths = v.maybe_odd(rng, str(shape), 0.1)
    index = subscript(rng, shape)
    return rng.choice([
        f"list(np.ndindex({lengths}))",
        f"list(np.ndindex(*{lengths}))",
        f"list(np.ndenumerate({array(rng, shape)}))",
        f"i = np.ndindex({lengths})\n[next(i), next(i), iter(i) is i, vars(i)]",
        f"np.s_[{index}], np.index_exp[{index}]",
    ])  # fmt: skip


MAKING_INDICES = [multi_index, multi_index, concatenator, concatenator, grid, triangle_indices, triangle_indices, open_mesh, enumerating]


def making_indices(rng):
    return rng.choice(MAKING_INDICES)(rng)


# References --------------------------------------------------------------------


def references(rng):
    """Code with elements that are objects, and how many references to two of them are left."""
    makers = [reading, writing, flat, selecting, along_axes, making_indices, iterators.case, records.case]
    text = ""
    while "10**30" not in text:
        text = rng.choice(makers)(rng)
    return v.counting_references(text)


# Other classes -----------------------------------------------------------------

# What can be made of a number, of a text, and of a list or an array. Most functions take those of
# the first group for the same thing.
CLASSES = {
    "number": (
        """
            Index({}); np.int64({}); np.array({}); np.array({}, object); np.array({}).view(Subclass); type('Int', (int,), {{}})({})
        """,
        """
            Number({}); Sequence({}); ArrayLike({}); [{}]; ({},); np.array([{}]); np.asmatrix({}); np.uint8({}); np.float32({})
            np.complex128({}); bool({}); float({}); str({}); np.str_({}); decimal.Decimal({}); fractions.Fraction({}); np.ma.array({})
            np.timedelta64({}); range({}); datetime.timedelta({})
        """,
    ),
    "text": (
        """
            np.str_({}); {}.encode(); type('Text', (str,), {{}})({}); np.array({}, 'T')[()]
        """,
        """
            np.array({}); np.array([{}]); np.array({}, object); [{}]; ({},); {} + '\\0'; {}.upper(); {}[:1]; [*{}]; Sequence(*{})
            ArrayLike({}); np.char.array([{}]); np.array({}, 'T')
        """,
    ),
    "array": (
        """
            ArrayLike({}); ArrayLike({}, '__array_interface__'); ArrayLike({}, '__array_struct__'); np.array({}).tolist()
            np.array({}).view(Subclass); np.ma.array({}); np.array({}, object); memoryview(np.array({})); [*{}]; (*{},); Sequence(*{})
            type('List', (list,), {{}})({}); type('Tuple', (tuple,), {{}})({}); collections.deque({})
        """,
        """
            np.asmatrix({}); np.array({}).flat; iter({}); map(np.array, {}); np.array({}, 'S9').tobytes(); np.array([{}]); np.array({}).T
            [ArrayLike(x) for x in {}]; [np.asmatrix(x) for x in {}]; [Sequence(x) for x in {}]; np.squeeze({}); np.array({}).astype('f8')
            np.array({}).astype('U3'); np.rec.array([{}]); np.char.array({})
        """,
    ),
}
STRANGE = """
    decimal.Decimal('1.5'); fractions.Fraction(1, 2); datetime.date(2020, 1, 2); datetime.datetime(2020, 1, 2, 3); datetime.timedelta(3)
    datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc); len; type(None); NotImplemented; Exception('x'); Index(1, lambda: 1 / 0)
    Number('2'); Number(None); Index(True); Index(2**70); Sequence(1, 2); ArrayLike([1, 2]); ArrayLike([1, 2], '__array_interface__')
    np.array([(1, 2)], 'i4,i4')[0]; np.rec.array([(1, 2)]); np.str_('ab'); np.bytes_(b'12'); np.void(b'abc'); np.datetime64('2020-01')
    np.timedelta64(3, 'h'); np.array('7', 'T')[()]; np.ma.masked; np.ma.array([1, 2], mask=[0, 1]); iter([1, 2]); {1: 2}; {1, 2}
    bytearray(2); None; ...; slice(1)
"""


def parts_of(node, is_part=False):
    """The indices, arguments and assigned values in some code, and the items of those that are lists.

    If one of them is a call, its arguments do not count: they only say how an array is made.
    """
    attempted = isinstance(node, ast.Call) and getattr(node.func, "id", None) == "attempt"
    if is_part:
        parts = [node, *getattr(node, "elts", [])]
        if not any(isinstance(part, ast.Slice | ast.Starred | ast.Lambda) for part in parts):
            yield node
        if isinstance(node, ast.Call) and not attempted:
            return
    match node:
        case ast.Call(args=arguments):
            parts = arguments[attempted:]
        case ast.Subscript(slice=part) | ast.keyword(value=part) | ast.Assign(value=part) | ast.AugAssign(value=part):
            parts = [part]
        case ast.List() | ast.Tuple() | ast.Slice() if is_part:
            parts = [*ast.iter_child_nodes(node)]
        case _:
            parts = []
    for child in ast.iter_child_nodes(node):
        yield from parts_of(child, child in parts)


def kind_of(expression):
    """What an expression stands for, as far as one can see it."""
    match expression:
        case ast.UnaryOp() | ast.BinOp() | ast.Constant(value=int() | float() | complex()):
            return "number"
        case ast.Constant(value=str() | bytes()):
            return "text"
        case ast.Constant():
            return "constant"
    return "array"


def replacement(rng, kind, text):
    """An object of another class in place of an expression, whose text is given."""
    if kind == "constant" or rng.random() < 0.1:
        template = STRANGE.replace("{", "{{").replace("}", "}}")
    else:
        template = rng.choices(CLASSES[kind], [5, 1])[0]
    return rng.choice(re.split(r"[;\n]\s*", template.strip())).format(text)


def unusual(rng):
    """Code in which an index, an argument or a value is an object of another class."""
    makers = [reading, writing, flat, selecting, along_axes, making_indices, iterators.case, records.case]
    code = rng.choice(makers)(rng)
    for _ in range(rng.choice([1, 1, 1, 2])):
        *_, last = ast.parse(code).body
        parts = [part for part in parts_of(last) if hasattr(part, "lineno")]
        if not parts:
            return unusual(rng)
        part = rng.choice(parts)
        # The positions are those of bytes.
        text = code.encode()
        lines = [0, *itertools.accumulate(map(len, text.splitlines(keepends=True)))]
        start, end = lines[part.lineno - 1] + part.col_offset, lines[part.end_lineno - 1] + part.end_col_offset
        before, old, after = text[:start].decode(), text[start:end].decode(), text[end:].decode()
        if isinstance(part, ast.Tuple | ast.Compare | ast.BoolOp | ast.IfExp) and not old.startswith("("):
            old = f"({old})"
        code = f"{before}{replacement(rng, kind_of(part), old)}{after}"
    modules = [name for name in ["collections", "datetime", "decimal", "fractions"] if f"{name}." in code]
    return "".join(f"import {name}\n" for name in modules) + code


# Side effects ------------------------------------------------------------------

# What an object can do to an array or an iterator. The dtype and the number of dimensions must
# stay: NumPy goes on with the old ones, and then uses memory that it has freed.
ACTIONS = {
    "a": """
        a.fill(1); a.setflags(write=False); a.byteswap(True); a.sort(); a.__setitem__(..., a[::-1])
        setattr(a, 'shape', a.shape[::-1])
    """,
    "f": "next(f); a.fill(1)",
    "it": """
        next(it); it.reset(); it.close(); it.remove_multi_index(); it.enable_external_loop(); it.remove_axis(0)
        it.copy(); setattr(it, 'iterindex', 1)
    """,
}
ACTIONS = {
    name: [action.strip() for action in actions.strip().replace("\n", ";").split(";")]
    for name, actions in ACTIONS.items()
}


def interrupted(rng):
    """Code with an integer that does something to an array or an iterator when it is converted."""
    makers = [reading, writing, flat, selecting, along_axes, iterators.stepping]
    while True:
        statements, _, line = rng.choice(makers)(rng).rpartition("\n")
        names = [name for name in ACTIONS if f"\n{name} = " in f"\n{statements}"]
        if not names:
            continue
        actions = ACTIONS[rng.choice(names)]
        if "'ranged'" in statements and "'buffered'" not in statements:
            # Without the external loop. NumPy forgets then where the range ends.
            actions = [action for action in actions if "external_loop" not in action]
        line = v.interrupted(rng, line, actions)
        if line:
            return f"{statements}\n{line}"
