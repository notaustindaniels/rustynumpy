"""Random calls of everything that takes positions or masks: indexing, `take`, `put`, `choose`,
`repeat`, `nonzero`, `where`, `ravel_multi_index`, `ufunc.at`, ... Memory layouts are the main
point: axes in any order, gaps, negative and zero strides, elements that are not aligned.

`SCALE=<number>` in the environment asks for that many times as many cases, `SEED` for others.
"""

import os
import warnings

import golden
import numpy as np
from golden import Golden, StringDType

rng = np.random.default_rng(int(os.environ.get("SEED", 20250917)))
scale = float(os.environ.get("SCALE", 1))
if scale > 1:
    golden.MAX_SIZE = 1 << 30
g = Golden("core", "index_fuzz", duplicates="skip")

NUMBERS = [np.dtype(c) for c in "?bBhHiIlLqQefdFD"]
SWAPPED = [np.dtype(c) for c in (">i2", ">u4", ">i8", ">f4", ">f8", ">c16", ">f2")]
STRINGS = [np.dtype(c) for c in ("S1", "S3", "S8", "S17", "U1", "U2", ">U3")]
OTHERS = [
    *(np.dtype(c) for c in ("M8[s]", "m8[us]", "V1", "V5", "V16", "i4,f8", "O", "i1,O")),
    np.dtype([("a", "i1"), ("b", ">f4", (2,)), ("c", "S2")]),
    np.dtype({"names": ["x", "y"], "formats": ["i2", "f4"], "offsets": [2, 8], "itemsize": 16}),
    StringDType(),
]
DTYPES = NUMBERS * 2 + SWAPPED + STRINGS + OTHERS
INTEGERS = [np.dtype(c) for c in "bBhHiIlLqQ"] + [np.dtype(c) for c in (">i2", ">u4", ">i8", ">u8")]
OBJECTS = [None, 0, 1, 2.5, "a", "", (1, 2), True, 10**20, b"z", -3]


def number(low, high=None):
    return int(rng.integers(low, high))


def chance(p):
    return rng.random() < p


def pick(items):
    return items[number(len(items))]


def content(dtype, n):
    """`n` elements with many zeros and special values."""
    if dtype.subdtype:
        base, shape = dtype.subdtype
        return content(base, n * int(np.prod(shape))).reshape((n, *shape))
    out = np.zeros(n, dtype)
    if dtype.names:
        for name in dtype.names:
            out[name] = content(dtype[name], n)
    elif dtype.kind == "b":
        out[:] = rng.random(n) < pick([0.1, 0.5, 0.9])
    elif dtype.kind in "iu":
        info = np.iinfo(dtype)
        out[:] = rng.integers(max(info.min, -100), min(info.max, 100), n)
        out[rng.random(n) < 0.1] = pick([info.min, info.max, 0, 0])
    elif dtype.kind in "fc":
        out[:] = np.round(rng.normal(size=n) * 10, 1)
        if dtype.kind == "c":
            out += 1j * np.round(rng.normal(size=n), 1).astype(dtype)
        special = [0.0, -0.0, np.inf, -np.inf, np.nan, np.finfo(dtype).max]
        for i in np.nonzero(rng.random(n) < 0.12)[0]:
            out[i] = pick(special)
    elif dtype.kind in "mM":
        out[:] = rng.integers(-1000, 1000, n).astype("i8").astype(dtype)
    elif dtype.kind == "V":
        out[:] = np.frombuffer(rng.bytes(n * dtype.itemsize), dtype)
    else:
        words = OBJECTS if dtype.kind == "O" else ["", "a", "0", " ", "xyz", "long text " * 3]
        for i in range(n):
            out[i] = pick(words)
    return out


def array(dtype, shape):
    """Array with random memory layout."""
    dtype, ndim = np.dtype(dtype), len(shape)
    if dtype.hasobject or chance(0.35):
        order = rng.permutation(ndim)
        a = content(dtype, int(np.prod(shape))).reshape([shape[i] for i in order])
        a = a.transpose(np.argsort(order))
        return a[tuple(slice(None, None, pick([1, 1, 1, -1])) for _ in shape)] if ndim else a
    strides, step, first = [0] * ndim, dtype.itemsize, 0
    for axis in rng.permutation(ndim):
        n = shape[axis]
        if chance(0.15):
            step += dtype.itemsize * number(1, 3)
        if chance(0.05):
            step += 1
        if chance(0.07):
            continue
        strides[axis] = step if chance(0.7) else -step
        first += max(n - 1, 0) * step * (strides[axis] < 0)
        step *= max(n, 1)
    size = sum(abs(s) * max(n - 1, 0) for s, n in zip(strides, shape)) + dtype.itemsize
    start = int(chance(0.08))
    memory = np.zeros(start + max(size, step), "u1")
    data = content(dtype, size // dtype.itemsize + 1).tobytes()[:size]
    memory[start : start + size] = np.frombuffer(data, "u1")
    if dtype.kind == "b":
        memory[:] = memory != 0
    offset = start + (0 if 0 in shape else first)
    return np.ndarray(shape, dtype, memory, offset=offset, strides=strides)


def writable(a):
    return a.copy() if a.size and 0 in a.strides or not a.flags.writeable else a


def random_shape(most=5, size=200):
    while True:
        ndim = pick([0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 5][: 2 * most + 1])
        lengths = [0, 1, 1, 2, 2, 3, 3, 4, 5, 7] if chance(0.35) else [1, 2, 3, 4]
        shape = tuple(pick(lengths) for _ in range(ndim))
        if np.prod(shape, dtype=float) <= size:
            return shape


def part(shape, wrong=0.0):
    """A shape that is broadcast to this one, or sometimes not."""
    shape = [1 if chance(0.25) else n for n in shape]
    if chance(0.25):
        shape = shape[number(len(shape) + 1) :]
    if chance(wrong):
        shape = [1] * number(1, 3) + shape
    if shape and chance(wrong):
        shape[number(len(shape))] = pick([0, 2, 3, 6])
    return tuple(shape)


def positions(n, shape, wrong=0.05, dtypes=INTEGERS):
    """Array of positions for an axis of length `n`."""
    dtype = pick(dtypes) if chance(0.5) else np.dtype("l")
    a = writable(array(dtype, shape))
    signed = dtype.kind == "i"
    values = rng.integers(-n if signed else 0, n, shape) if n else np.zeros(shape, int)
    if a.size and chance(wrong):
        values = np.array(values)
        for _ in range(number(1, 4)):
            bad = pick([n, n + 1, 2 * n, 100, *([-n - 1, -n - 2, -128] if signed else [])])
            values.flat[number(a.size)] = bad
    a[...] = np.clip(values, np.iinfo(dtype).min, np.iinfo(dtype).max)
    return a


def mask(shape, count):
    """Mask with about `count` true elements, sometimes of a wrong shape."""
    flags = np.zeros(shape, bool)
    flags.flat[rng.permutation(flags.size)[:count]] = True
    a = writable(array("?", shape))
    a[...] = flags
    return a[..., :-1] if chance(0.03) else a


def random_index(shape, arrays=0.5, wrong=0.05):
    common = pick([(), (1,), (2,), (3,), (4,), (1, 1), (2, 3), (3, 1), (2, 2, 2), (0,), (2, 0)])
    if chance(0.01):
        common = (600,)
    out, axis, dots = [], 0, False
    while axis < len(shape):
        n = shape[axis]
        if chance(0.08):
            out.append(None)
        if chance(0.03):
            out.append(pick([True, False, np.array(True)]))
        if not dots and chance(0.12):
            dots = True
            out.append(...)
            axis += number(0, len(shape) - axis + 1)
        elif not dots and chance(0.12):
            break
        elif chance(arrays):
            out.append(positions(n, part(common, 0.02), wrong))
            axis += 1
        elif chance(0.25):
            count = number(1, len(shape) - axis + 1)
            out.append(mask(shape[axis : axis + count], pick([1, 2, 3, 4, *common[-1:]])))
            axis += count
        elif chance(0.4):
            i = number(-n, n) if n else 0
            i = pick([n, -n - 1]) if chance(wrong) else i
            out.append(pick([i, i, np.array(i), np.array(i, ">i4")]))
            axis += 1
        else:
            ends = [None if chance(0.4) else number(-n - 3, n + 4) for _ in range(2)]
            step = pick([None, None, 1, -1, 2, -2, 3, 2**62, -(2**63)])
            out.append(slice(*ends, step))
            axis += 1
    if chance(0.05):
        out.append(pick([None, 0, slice(None), np.array([1.5])]))
    return out[0] if len(out) == 1 and chance(0.6) else tuple(out)


def result_shape(shape, index):
    try:
        return np.shape(np.empty(shape)[index])
    except IndexError:
        return ()


def convertible(dtype):
    """Dtype of values for `dtype`, which have to be converted without undefined results."""
    if dtype in NUMBERS and chance(0.4):
        kinds = {"b": "?", "i": "?bhi", "u": "?BHI", "f": "?bhilefd", "c": "?bhilefdFD"}
        return np.dtype(pick(kinds[dtype.kind]))
    return dtype


def attempt(op, f, *args, **kwargs):
    try:
        with warnings.catch_warnings():
            g.case(op, f, *args, **kwargs)
    except (TypeError, ValueError):
        pass  # what cannot be recorded


def times(n):
    return range(int(n * scale))


def getitem(a, index):
    return a[index]


def setitem(a, index, value):
    a[index] = value


def indexing():
    for _ in times(900):
        dtype, shape = pick(DTYPES), random_shape()
        a, index = array(dtype, shape), random_index(shape)
        attempt("getitem", getitem, a, index)
        a = writable(array(dtype, shape))
        selected = result_shape(shape, index)
        value = array(convertible(dtype), part(selected, 0.05))
        attempt("setitem", setitem, a, index, value, mutates=0)


def selection():
    modes = ["raise", "wrap", "clip"]
    for _ in times(300):
        dtype, mode = pick(DTYPES), pick(modes)
        a = array(dtype, random_shape(4, 100))
        axis = pick([None, *range(-a.ndim, a.ndim)]) if chance(0.95) else 7
        n = a.size if axis in (None, 7) else a.shape[axis]
        if n == 0 and mode == "wrap":
            mode = "clip"  # NumPy counts forever
        reach = n if mode == "raise" else 3 * n + 2

        indices, kwargs = positions(reach, random_shape(2, 20)), {}
        if chance(0.4):
            valid = axis != 7 and n
            wanted = np.take(np.empty(a.shape), indices, axis, mode="clip") if valid else 0
            kwargs = {"out": writable(array(convertible(dtype), np.shape(wanted)))}
            kwargs["out"].flags.writeable = chance(0.9)
        attempt("take", np.take, a, indices, axis=axis, mode=mode, mutates=tuple(kwargs), **kwargs)
        attempt("compress", np.compress, array(pick(DTYPES), (number(n + 2),)), a, axis=axis)
        counts = np.abs(positions(5, pick([(n,), (n,), (1,), ()]), 0, INTEGERS[:6]))
        attempt("repeat", np.repeat, a, counts, axis=axis)

        a, reach = writable(a), a.size if mode == "raise" else 3 * a.size + 1
        indices = positions(reach, random_shape(2, 20), dtypes=INTEGERS[:6])
        values = array(convertible(dtype), pick([(), (1,), (2,), (0,), (5,), a.shape]))
        attempt("put", np.put, a, indices, values, mode=mode, mutates=0)
        flags = array(pick([np.dtype("?"), pick(DTYPES)]), a.shape)
        attempt("putmask", np.putmask, a, flags, values, mutates=0)
        attempt("place", np.place, a, flags, values, mutates=0)

        common, count = random_shape(3, 40), number(1, 6)
        choices = [array(convertible(dtype), part(common)) for _ in range(count)]
        which = positions(count if mode == "raise" else 20, part(common), 0.1, INTEGERS[:6])
        attempt("choose", np.choose, which, choices, mode=mode)


def searches():
    for _ in times(300):
        a = array(pick(DTYPES), random_shape())
        attempt("nonzero", np.nonzero, a)
        axes = tuple(rng.permutation(a.ndim)[: number(a.ndim + 1)].tolist())
        attempt("count_nonzero", np.count_nonzero, a, axis=axes, keepdims=chance(0.5))
        attempt("count_nonzero", np.count_nonzero, a, keepdims=True)
        common, dtype = random_shape(4, 60), pick(DTYPES)
        x, y = array(dtype, part(common)), array(convertible(dtype), part(common))
        attempt("where", np.where, array(pick(["?", pick(DTYPES)]), part(common)), x, y)
        offset, axis1, axis2 = number(-6, 7), number(-4, 5), number(-4, 5)
        attempt("diagonal", np.diagonal, a, offset, axis1, axis2)

        lengths = [1, 2, 3, 5, 7, 0 if chance(0.1) else 4, 2**20, 2**31]
        dims, order = tuple(pick(lengths) for _ in range(number(5))), pick("CF")
        size = min(np.prod(dims, dtype=object), 2**61)
        indices = np.abs(positions(size, random_shape(2, 20)))
        attempt("unravel_index", np.unravel_index, indices, dims, order=order)
        mode = pick(["raise", "wrap", "clip"])
        parts = [positions(min(n, 40) * (1 if mode == "raise" else 3), part(common)) for n in dims]
        attempt("ravel_multi_index", np.ravel_multi_index, parts, dims, mode=mode, order=order)


def ufunc_at():
    ufuncs = [np.add, np.subtract, np.multiply] * 3
    ufuncs += [np.hypot, np.copysign, np.logaddexp, np.sqrt, np.isnan, np.floor]
    ufuncs += [np.maximum, np.minimum, np.fmax, np.fmin, np.divide, np.floor_divide, np.remainder]
    # Not `absolute`: rounding of complex numbers depends on the CPU.
    ufuncs += [np.power, np.negative, np.less, np.bitwise_xor, np.logical_and, np.sign]
    for _ in times(700):
        ufunc, dtype, shape = pick(ufuncs), pick([*NUMBERS, *SWAPPED]), random_shape(4)
        a, index = writable(array(dtype, shape)), random_index(shape, 0.7, 0.03)
        selected, operands = result_shape(shape, index), ()
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if ufunc.nin == 2:
                operands = (array(pick([dtype, pick(NUMBERS)]), part(selected)),)
        if ufunc.nin == 2 and a.ndim == operands[0].ndim == 1 < len(selected):
            continue  # NumPy reads from behind the end of `b`
        if ufunc is np.power and dtype.kind in "biu" and operands[0].dtype.kind == "i":
            if operands[0].dtype != dtype or not (dtype.isnative and a.flags.aligned):
                # NumPy copies a buffer that nobody has written if an exponent is negative.
                operands = (writable(operands[0]),)
                operands[0][...] &= 7
        errors = pick(["", " ignore"])

        def call(*args, ufunc=ufunc, errors=errors):
            with np.errstate(**({"all": "ignore"} if errors else {})):
                return ufunc.at(*args)

        attempt("at " + ufunc.__name__ + errors, call, a, index, *operands, mutates=0)


def found():
    """What random cases have found, and what they do not reach."""
    # The order of the index array itself decides which position an error is about.
    index = np.arange(100, 108, dtype=">i2").reshape(2, 2, 2)[::-1, ::-1, ::-1]
    a = np.zeros((2, 4), "i2")
    attempt("setitem", setitem, a, (..., index), 1, mutates=0)
    attempt("getitem", getitem, a, (..., index))
    attempt("at add", np.add.at, a, (..., index), np.ones((), "i2"), mutates=0)
    # Masks count as often as they have axes.
    a = np.zeros((2, 2, 2))
    for count in (125, 126, 127):
        attempt("getitem", getitem, a, (np.ones(a.shape, bool), *[None] * count))
    # Loops for many elements may round products only once. This one never does.
    a = np.array([[6.5 - 0.1j, 2.2 + 0.1j, -2.9 + 0.9j]] * 2)
    for index in [(), (0,), ([0, 1],)]:
        attempt("at multiply", np.multiply.at, a.copy(), index, np.array(5.8 + 0.8j), mutates=0)
    # The product is too large before a 0 follows.
    index = np.broadcast_to(np.int8(0), (2**31, 2**30))
    attempt("setitem", setitem, np.zeros((1, 8, 0)), index, 1, mutates=0)
    for dims in [(2**31, 2, 2**31, 0), (0, 2**31, 2, 2**31), (2**31, 0, 2**31, 2**31)]:
        attempt("unravel_index", np.unravel_index, np.zeros(2, int), dims, order="C")
    # Steps that wrap around to the smallest integer.
    a = np.zeros((2, 2, 7, 1), "S5")
    attempt("getitem", getitem, a, (slice(-4, None, 2**62), ..., np.zeros((2, 2), int)))
    # No positions, at an odd address.
    nothing = np.ndarray((0,), "l", np.zeros(17, "u1"), offset=1)
    attempt("put", np.put, np.arange(3), nothing, [7, 8], mode="raise", mutates=0)
    attempt("take", np.take, np.arange(3), nothing, axis=0, mode="raise")
    attempt("repeat", np.repeat, np.arange(0), nothing, axis=0)
    # `out` is converted before anything else is wrong with it.
    out = np.array([np.nan, 1e30], "f4")
    out.flags.writeable = False
    attempt("take", np.take, np.arange(3), np.array([0, 1]), axis=0, out=out, mode="clip")
    # The dtype of a single element is named in another way.
    a = np.array((1, 2.0), "i4,f8")
    attempt("count_nonzero", np.count_nonzero, a, keepdims=True)
    for dtype in ("l", "U2", "?"):
        a = np.ndarray((1, 2, 7, 0, 1), dtype, bytes(1000), strides=(56, 64, 8, 56, 56))
        attempt("count_nonzero", np.count_nonzero, a, axis=(4, 1, 3), keepdims=True)
    # Signalling NaNs are noticed where elements are converted to flags.
    for dtype, bits in [("e", 0x7C01), ("f", 0x7F800001), ("d", 0x7FF0000000000001)]:
        for order in "<>":
            a = np.zeros((4, 6), f"{order}u{np.dtype(dtype).itemsize}")
            a[1, 2] = a[2, 1] = bits
            a[2, 0] = np.ones(1, order + dtype).view(a.dtype)[0]
            for a in (a.view(order + dtype), a.view(order + dtype.upper()) if dtype != "e" else a):
                for axis in (0, 1, None):
                    attempt("count_nonzero", np.count_nonzero, a, axis=axis, keepdims=True)
                attempt("count_nonzero", np.count_nonzero, a)
                attempt("nonzero", np.nonzero, a)
                attempt("where", np.where, a, 1, 2)
                attempt("putmask", np.putmask, np.arange(a.size), a, [7], mutates=0)
                attempt("place", np.place, np.arange(a.size), a, [7], mutates=0)


found()
indexing()
selection()
searches()
ufunc_at()
g.save()
