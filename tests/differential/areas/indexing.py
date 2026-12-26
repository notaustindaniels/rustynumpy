"""Everything that reads, writes or arranges elements by their position.

* `reading`, `writing`: ``a[i]``, ``a[i] = x`` and ``a[i] += x`` with all kinds of indices
* `flat`: iterators over all elements, ``a.flat``
* `selecting`: ``take``, ``put``, ``choose``, ``compress``, ``where``, ``select``, ...
* `along_axes`: diagonals, ``take_along_axis``, ``delete``, ``insert``, ``append``, ...
* `making_indices`: ``ix_``, ``unravel_index``, ``r_``, ``mgrid``, ``tril_indices``, ...
* iterators.py: ``nditer``, ``broadcast`` and arrays with unusual strides
* records.py: structured arrays, records and ``numpy.lib.recfunctions``
"""

import math
import warnings

import numpy

import values as v
from areas import iterators, records
from compare import helpers_for

DTYPES = [*v.NUMBERS, *v.OTHERS, "T", *v.STRUCTS]
NAMESPACE = {"np": numpy, **helpers_for(numpy)}


def case(rng):
    [make] = rng.choices(
        [reading, writing, flat, selecting, along_axes, making_indices, iterators.case, records.case],
        [16, 20, 8, 18, 12, 10, 24, 16],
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


def array(rng, shape, dtypes=None, layout=0.6):
    """An array of any dtype, though more often one of numbers."""
    dtype = rng.choice(dtypes or (v.NUMBERS if rng.random() < 0.5 else DTYPES))
    return v.array(rng, v.swapped(rng, dtype), shape, layout)


def writeable(rng, make):
    """An array from a function that makes random ones. Few of them are read-only."""
    while True:
        text = make()
        if rng.random() < 0.05 or not ("readonly(" in text or "broadcast_to(" in text):
            return text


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


def positions(rng, n, shape, wrong=0.03):
    """Lists or arrays of integers for a dimension of length n."""
    spread = n + 2 if rng.random() < wrong else n
    dtype = rng.choice(v.INTEGERS) if rng.random() < 0.5 else "i8"
    low = 0 if dtype[0] == "u" or rng.random() < 0.4 else -spread
    if 0 in shape or spread == 0:
        return f"np.zeros({shape}, {rng.choice([dtype, dtype, 'f8'])!r})" if shape != (0,) else "[]"
    data = v.nested(rng, shape, lambda: str(rng.randrange(low, spread)))
    if rng.random() < 0.3:
        return data
    if rng.random() < wrong:
        dtype = rng.choice(["f8", "O", "U1", "m8", "c8", "S2"])
    return v.laid_out(rng, f"np.array({data}, {v.swapped(rng, dtype)!r})", shape, 0.4)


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
    return v.laid_out(rng, f"np.array({data})", shape, 0.4)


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
                covered = v.shape(rng, len(covered))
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


def indexed(rng, dtypes=DTYPES):
    """An array of any dtype and an index for it, with the shape of the result."""
    shape = v.shape(rng)
    dtype = rng.choice(v.NUMBERS if rng.random() < 0.4 else dtypes)
    a = writeable(rng, lambda: v.array(rng, v.swapped(rng, dtype), shape))
    a = rng.choice([f"np.asmatrix({a})", f"{a}.view(Subclass)"]) if rng.random() < 0.08 else a
    if not isinstance(dtype, str) or "," in dtype:
        if rng.random() < 0.5:
            return a, field_subscript(rng, dtype), shape, dtype
    index = subscript(rng, shape)
    return a, index, shape_of(shape, index), dtype


def reading(rng):
    """``a[i]``: the result, and whether it is a view."""
    a, index, *_ = indexed(rng)
    if rng.random() < 0.05:
        # Scalars can be indexed, too.
        a = rng.choice([v.scalar(rng), "np.str_('abc')", "np.bytes_(b'xyz')", "np.datetime64('2000', 'D')"])
        index = rng.choice(["()", "...", "None", "0", "..., None", "-1", "0:2", "'a'", "[0]", "True", index])
    if rng.random() < 0.05:
        index = rng.choice(["i for i in range(0)", "len(a)", "a", "a.shape", "a.size - 1", "np.s_[1:]", "np.index_exp[..., 0]"])
        if index.startswith("i for"):
            index = "()"
    text = f"a = {a}\nb = a[{index}]\n"
    return text + rng.choice(["getattr(b, 'base', None) is a", "np.shares_memory(a, b)", "type(b)", "list(a)", "len(a)", "a.item(0)"])


OPERATORS = "+= -= *= /= //= %= **= <<= >>= &= |= ^= @=".split()


def writing(rng):
    """``a[i] = x`` and ``a[i] += x``, also with values that overlap the array."""
    operator = "=" if rng.random() < 0.75 else rng.choice(OPERATORS)
    a, index, shape, dtype = indexed(rng, DTYPES if operator == "=" else v.INTEGERS)
    chosen = rng.random()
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
    if rng.random() < 0.01:
        return f"a = {a}\ndel a[{index}]"
    return f"a = {a}\na[{index}] {operator} {x}"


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
    a = subclassed(rng, writeable(rng, lambda: array(rng, shape)))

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

MODES = ["'raise'", "'wrap'", "'clip'", "'raise'", "'wrap'", "'clip'", "'r'", "'WRAP'", "0", "1", "'x'", "None", "3", "b'clip'"]


def mode(rng):
    return rng.choice(MODES[:6] if rng.random() < 0.85 else MODES)


def with_out(rng, statements, call, probability=0.25):
    """Code with a call, which maybe gets an output array."""
    if rng.random() >= probability:
        return statements + call
    result = numpy.asarray(evaluate(call, statements))
    chosen = rng.random()
    shape = result.shape if chosen > 0.08 else v.shape(rng)
    dtype = result.dtype.char if result.dtype.kind in "bO" else result.dtype.str
    if chosen > 0.7 or result.dtype.kind in "VT":
        dtype = rng.choice(DTYPES)
    if chosen > 0.95 and "a = " in statements:
        out = rng.choice(["a", "a[::-1]", "a.T", "a[:1]"])
    else:
        out = writeable(rng, lambda: v.array(rng, dtype, shape))
    return f"{statements}out = {v.maybe_odd(rng, out, 0.02)}\n{call[:-1]}, out=out)"


def take(rng):
    shape = v.shape(rng)
    axis = v.axis(rng, len(shape), none=0.35, several=0.02)
    n = math.prod(shape) if axis == "None" or not shape else shape[int(axis) % len(shape)] if axis.lstrip("-").isdigit() else 2
    indices = positions(rng, n, v.shape(rng, rng.choice([0, 1, 1, 2]), 3), 0.25)
    if rng.random() < 0.1:
        indices = rng.choice([position(rng, n), v.array(rng, rng.choice(v.NUMBERS), (2,)), v.odd(rng)])
    arguments = f"{indices}{v.keywords(rng, axis=(0.8, axis), mode=(0.5, mode(rng)))})"
    statements = f"a = {subclassed(rng, array(rng, shape))}\n"
    return with_out(rng, statements, rng.choice(["a.take(", "np.take(a, "]) + arguments)


def put(rng):
    shape = v.shape(rng)
    size = math.prod(shape)
    count = rng.choice([1, 2, 3, 5])
    indices = positions(rng, size, (count,), 0.25) if rng.random() < 0.9 else v.odd(rng)
    x = value(rng, (rng.choice([1, 2, count]),))
    arguments = f"{indices}, {x}{v.keywords(rng, mode=(0.5, mode(rng)))})"
    a = subclassed(rng, writeable(rng, lambda: array(rng, shape)))
    return f"a = {a}\n{rng.choice(['a.put(', 'np.put(a, '])}{arguments}"


def choose(rng):
    shape = v.shape(rng)
    count = rng.choice([1, 2, 2, 3, 3, 4])
    choices = [array(rng, v.broadcastable(rng, shape)) for _ in range(count)]
    if rng.random() < 0.15:
        choices = [v.number(rng) for _ in range(count)]
    choices = f"[{', '.join(choices)}]"
    if rng.random() < 0.1:
        choices = array(rng, (count, *shape))
    selector = positions(rng, count, v.broadcastable(rng, shape), 0.25)
    keywords = v.keywords(rng, mode=(0.6, mode(rng)))
    call = f"np.array({selector}).choose({choices}{keywords})" if rng.random() < 0.3 else f"np.choose({selector}, {choices}{keywords})"
    return with_out(rng, "", call)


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
    condition = mask(rng, shape if rng.random() < 0.85 else v.shape(rng))
    if rng.random() < 0.15:
        condition = array(rng, shape)
    x = value(rng, (rng.choice([1, 2, 3, 5]),) if rng.random() < 0.8 else shape)
    statements = f"a = {subclassed(rng, writeable(rng, lambda: array(rng, shape)))}\n"
    return statements + rng.choice([
        f"np.place(a, {condition}, {x})",
        f"np.putmask(a, {condition}, {x})",
        f"np.extract({condition}, a)",
        f"np.copyto(a, {x}, where={condition}{v.keywords(rng, casting=(0.5, repr('unsafe')))})",
        f"np.place(a, {condition}, a[:1])",
        f"np.putmask(a, {condition}, a[::-1])",
        f"np.putmask(a[1:], {condition}, a[:-1])",
    ])  # fmt: skip


def where(rng):
    shape = v.shape(rng)
    condition = mask(rng, v.broadcastable(rng, shape))
    if rng.random() < 0.25:
        condition = array(rng, v.broadcastable(rng, shape))
    if rng.random() < 0.25:
        return f"np.where({v.maybe_odd(rng, condition)})"
    x, y = (v.number(rng) if rng.random() < 0.25 else array(rng, v.broadcastable(rng, shape)) for _ in range(2))
    if rng.random() < 0.4:
        dtype = rng.choice(DTYPES)
        x, y = (v.array(rng, v.swapped(rng, dtype), v.broadcastable(rng, shape)) for _ in range(2))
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
    functions = ["lambda x: -x", "lambda x: x + 1", "lambda x: x[::-1]", "lambda x, *y, **z: x * len(y) + len(z)", "np.sqrt", "len"]
    chosen = [rng.choice(functions) if rng.random() < 0.6 else v.number(rng) for _ in range(count + rng.choice([0, 0, 1, 1, 2]))]
    conditions = conditions[0] if count == 1 and rng.random() < 0.5 else f"[{', '.join(conditions)}]"
    more = rng.choice(["", "", "", ", 1, 2", ", k=3"])
    return f"np.piecewise({subclassed(rng, array(rng, shape, v.NUMBERS))}, {v.maybe_odd(rng, conditions)}, [{', '.join(chosen)}]{more})"


def repeat(rng):
    shape = v.shape(rng)
    axis = v.axis(rng, len(shape), none=0.35, several=0.02)
    n = math.prod(shape) if axis == "None" or not shape else shape[int(axis) % len(shape)] if axis.lstrip("-").isdigit() else 2
    repeats = str(rng.randint(0, 3))
    if rng.random() < 0.6:
        count = rng.choice([n, n, n, 1, 2])
        repeats = v.laid_out(rng, f"np.array({[rng.randint(0, 3) for _ in range(count)]}, {rng.choice([*v.INTEGERS, 'f8'])!r})", (count,), 0.3)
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
        if rng.random() < 0.6:
            a = array(rng, (1,) * rng.randint(0, 3))
    elif chosen < 0.5:
        arguments = position(rng, size)
    else:
        arguments = ", ".join(position(rng, n) for n in shape)
        if chosen > 0.8:
            arguments = f"({arguments},)" if arguments else "()"
    if rng.random() < 0.08:
        arguments = rng.choice([v.odd(rng), "0, 0, 0, 0, 0", "*(0,) * 65", "(0,), 0", "None"])
    return f"{a}.item({arguments})"


SELECTING = [take, take, put, put, choose, compress, place, place, where, where, select, piecewise, repeat, nonzero, item]


def selecting(rng):
    return rng.choice(SELECTING)(rng)


# Along axes --------------------------------------------------------------------


def two_axes(rng, ndim):
    """Different axes, most of the time."""
    if ndim < 2 or rng.random() < 0.06:
        return v.axis(rng, ndim, 0.02, 0), v.axis(rng, ndim, 0.02, 0)
    return tuple(str(a - rng.choice([0, ndim])) for a in rng.sample(range(ndim), 2))


def diagonal(rng):
    ndim = rng.choice([2, 2, 2, 3, 3, 4, 1, 0])
    a = subclassed(rng, array(rng, v.shape(rng, ndim)))
    first, second = two_axes(rng, ndim)
    offset = v.maybe_odd(rng, v.integer(rng, rng.randint(-4, 4)))
    keywords = v.keywords(rng, offset=(0.6, offset), axis1=(0.5, first), axis2=(0.5, second))
    chosen = rng.random()
    if chosen < 0.3:
        return f"a = {a}\na.diagonal({keywords[2:]})"
    if chosen < 0.6:
        return f"a = {a}\nb = np.diagonal(a{keywords})\nb.base is a, b"
    if chosen < 0.7:
        return f"np.trace({array(rng, v.shape(rng, ndim), v.NUMBERS)}{keywords})"
    k = v.keywords(rng, k=(0.6, offset))
    name = rng.choice(["diag", "diag", "diagflat"])
    return f"np.{name}({subclassed(rng, array(rng, v.shape(rng, rng.choice([0, 1, 1, 2, 2, 3]))))}{k})"


def fill_diagonal(rng):
    ndim = rng.choice([2, 2, 2, 3, 4, 1])
    shape = v.shape(rng, ndim, 5) if ndim < 3 or rng.random() < 0.1 else (rng.randint(0, 3),) * ndim
    a = subclassed(rng, writeable(rng, lambda: array(rng, shape)))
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
    a = f"a = {subclassed(rng, writeable(rng, lambda: array(rng, shape)))}\n"
    if rng.random() < 0.5:
        return f"{a}np.take_along_axis(a, {indices}{v.keywords(rng, axis=(0.9, text))})"
    return f"{a}np.put_along_axis(a, {indices}, {value(rng, chosen)}, axis={text})"


def deletion(rng):
    """``delete`` and ``insert``, which accept the same kinds of indices."""
    shape = v.shape(rng)
    axis = v.axis(rng, len(shape), none=0.3, several=0.02)
    n = math.prod(shape) if axis == "None" or not shape else shape[int(axis) % len(shape)] if axis.lstrip("-").isdigit() else 2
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
    other = tuple(n if rng.random() < 0.95 else 2 for n in shape)
    return f"np.append({array(rng, shape)}, {value(rng, other)}{v.keywords(rng, axis=(0.8, axis))})"


def trim_zeros(rng):
    shape = v.shape(rng, rng.choice([1, 1, 1, 2, 3, 0]))
    kind = rng.choice([*v.NUMBERS, "O", "U1", "S1", "m8[s]", "T"])
    elements = ["0", "0", "0", "1", "2"] if kind not in ("U1", "S1", "T") else ["''", "''", "'a'"]
    data = v.nested(rng, shape, lambda: rng.choice(elements))
    filt = data if rng.random() < 0.3 else f"np.array({data}, {kind!r})"
    trim = rng.choice(["'fb'", "'f'", "'b'", "'B'", "'bf'", "''", "'x'", "None"])
    return f"np.trim_zeros({filt}{v.keywords(rng, trim=(0.5, trim), axis=(0.4, v.axis(rng, len(shape))))})"


def triangle(rng):
    """``tril`` and ``triu`` of arrays."""
    a = subclassed(rng, array(rng, v.shape(rng, rng.choice([2, 2, 2, 3, 1, 0]))))
    k = v.keywords(rng, k=(0.6, v.maybe_odd(rng, v.integer(rng, rng.randint(-4, 4)))))
    return f"np.{rng.choice(['tril', 'triu'])}({a}{k})"


ALONG_AXES = [diagonal, diagonal, fill_diagonal, along_axis, along_axis, deletion, deletion, deletion, append, trim_zeros, triangle]


def along_axes(rng):
    return rng.choice(ALONG_AXES)(rng)


# Functions that make indices ---------------------------------------------------


def multi_index(rng):
    """``ravel_multi_index`` and ``unravel_index``."""
    dims = v.shape(rng, rng.choice([1, 2, 2, 3, 3, 0]), 5)
    shape = v.shape(rng, rng.choice([0, 1, 1, 2]), 3)
    order = rng.choice(["'C'", "'F'", "'C'", "'F'", "'A'", "'K'", "None", "'x'", "0"])
    if rng.random() < 0.5:
        indices = positions(rng, math.prod(dims), shape, 0.15) if rng.random() < 0.9 else v.odd(rng)
        dims = rng.choice([str(dims), str(list(dims)), v.odd(rng)] if rng.random() < 0.2 else [str(dims)])
        name = rng.choice(["shape", "shape", "shape", "dims"]) if rng.random() < 0.3 else None
        return f"np.unravel_index({indices}, {f'{name}=' if name else ''}{dims}{v.keywords(rng, order=(0.5, order))})"
    indices = [positions(rng, n, v.broadcastable(rng, shape), 0.15) for n in dims]
    if rng.random() < 0.05:
        indices.append("0")
    indices = f"({', '.join(indices)},)" if indices else "()"
    if rng.random() < 0.2:
        indices = rng.choice([positions(rng, 3, (len(dims), *shape), 0.1), f"[{indices[1:-1]}]", v.odd(rng)])
    modes = mode(rng)
    if rng.random() < 0.3:
        modes = f"[{', '.join(mode(rng) for _ in range(rng.choice([len(dims), len(dims), 1])))}]"
    return f"np.ravel_multi_index({indices}, {v.maybe_odd(rng, str(dims))}{v.keywords(rng, mode=(0.5, modes), order=(0.4, order))})"


def concatenator(rng):
    """``r_`` and ``c_``"""

    def part():
        chosen = rng.random()
        if chosen < 0.3:
            return grid_slice(rng)
        if chosen < 0.45:
            return v.number(rng)
        if chosen < 0.55:
            return rng.choice(["'r'", "'c'", "'0'", "'-1'", "'0,2'", "'1,2,0'", "'0,3,1'", "'a'", "'0,'", v.odd(rng)])
        return array(rng, shape if rng.random() < 0.8 else v.shape(rng, 1))

    shape = v.shape(rng, rng.choice([1, 1, 2, 3]), 3)
    parts = [part() for _ in range(rng.choice([1, 2, 2, 3]))]
    if rng.random() < 0.3:
        parts.insert(0, rng.choice(["'r'", "'c'", "'0'", "'1'", "'-1'", "'0,2'", "'1,2,0'", "'0,3,1'", "'0,2,-1'"]))
    return f"np.{rng.choice('rc')}_[{', '.join(parts)}]"


def grid_slice(rng):
    """A slice for ``mgrid``, where an imaginary step is the number of points."""
    numbers = ["0", "1", "2", "5", "-3", "0.5", "2.5", "np.float32(3)", "np.int8(4)", "1e3", "", ""]
    steps = ["", "", ":1", ":2", ":-1", ":0.5", ":3j", ":1j", ":5j", ":0j", ":np.complex64(4j)", ":2.5j", ":np.float32(0.1)"]
    if rng.random() < 0.04:
        steps = [":0", ":'a'", ":None", ":[1]", ":np.nan"]
    stop = rng.choice(numbers[:-2] if rng.random() < 0.95 else numbers)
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
    n = v.maybe_odd(rng, v.integer(rng, rng.randint(-1, 5)))
    k = v.maybe_odd(rng, v.integer(rng, rng.randint(-4, 4)))
    m = v.maybe_odd(rng, v.integer(rng, rng.randint(0, 5)))
    square = (rng.randint(0, 4),) * rng.choice([2, 2, 3, 1])
    a = array(rng, square if rng.random() < 0.8 else v.shape(rng, rng.choice([1, 2, 3])))
    which = rng.choice(["tril", "triu"])
    return rng.choice([
        f"np.tri({n}{v.keywords(rng, M=(0.5, m), k=(0.5, k), dtype=(0.4, v.dtype(rng, DTYPES)))})",
        f"np.{which}_indices({n}{v.keywords(rng, k=(0.5, k), m=(0.5, m))})",
        f"np.{which}_indices_from({a}{v.keywords(rng, k=(0.5, k))})",
        f"np.diag_indices({n}{v.keywords(rng, ndim=(0.5, m))})",
        f"np.diag_indices_from({a})",
        f"np.mask_indices({n}, np.{which}{v.keywords(rng, k=(0.5, k))})",
        f"a = {a}\na[np.{which}_indices_from(a)] = {v.number(rng)}",
        f"a = {a}\na[np.diag_indices(len(a), a.ndim)]",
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
