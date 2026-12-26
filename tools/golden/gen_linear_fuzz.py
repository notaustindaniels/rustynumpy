"""Random calls of `dot`, `matmul` and the products related to them.

Numbers are integers, so that sums are exact in floating point too, or the extreme values of an
integer type. Operands have axes in any order with any steps, and outputs may have elements that
coincide. Cases whose name ends in `!` have infinities, NaN and zeros of both signs instead. They
run in `errstate(all="ignore")`, because it depends on fused operations in BLAS whether an infinity
that meets a NaN sets a floating point flag.
"""

from golden import *  # must come before numpy
import numpy as np
from numpy._core import multiarray
from numpy.lib.stride_tricks import as_strided

NAMES = ["dot", "inner", "vdot", "outer", "tensordot", "cross", "kron", "correlate", "convolve"]
FUNCTIONS = {name: getattr(np, name) for name in NAMES + ["matmul", "matvec", "vecmat", "vecdot"]}
FUNCTIONS["correlate_old"] = multiarray.correlate
BLAS = "fdFD"
LONGDOUBLES = "gG"
LENGTHS = [0, 1, 1, 2, 2, 3, 3, 4, 5, 7, 8, 9, 17]
SHORT = [0, 1, 2, 2, 3, 3]

g = Golden("core", "linear_fuzz", duplicates="skip")
rng = g.rng


def pick(items):
    return items[int(rng.integers(len(items)))]


def chance(p):
    return rng.random() < p


def values(char, shape, special=False):
    dtype = np.dtype(char)
    n = int(np.prod(shape, dtype=int))
    if dtype.kind in "iu" and chance(0.2):
        info = np.iinfo(dtype)
        x = rng.choice(np.array([info.min, info.max, info.max // 2, info.min // 3, 1, 3], dtype), n)
    elif dtype.kind == "b":
        x = rng.random(n) < 0.4
    elif dtype.kind == "u":
        x = rng.integers(0, 8, n)
    else:

        def part():
            if special:
                numbers = [np.inf, -np.inf, np.nan, 0.0, -0.0, 1.0, -2.0, 3.0]
                return rng.choice(numbers, n, p=[0.05, 0.05, 0.05, 0.1, 0.1, 0.2, 0.25, 0.2])
            return rng.integers(-7, 8, n)

        x = part()
        if dtype.kind == "c":
            real, x = x, np.empty(n, "D")
            x.real, x.imag = real, part()
    return x.astype(dtype).reshape(shape)


def laid_out(x, writeable=False):
    """The elements of `x` in some memory layout; if not `writeable` some may be repeated."""
    long = x.dtype.char in LONGDOUBLES
    kind = pick(["C", "F", "field", "broadcast", "swapped", "steps", "steps", "steps"])
    if kind == "field" and not long:
        out = np.zeros(x.shape, [("p", f"V{pick([1, 2, 4, 8])}"), ("x", x.dtype)])["x"]
        out[...] = x
        return out
    if kind == "broadcast" and not writeable and x.size:
        axis = int(rng.integers(max(x.ndim, 1)))
        return np.broadcast_to(x.take([0], axis) if x.ndim else x, x.shape)
    if kind == "swapped" and not long:
        return x.astype(x.dtype.newbyteorder(">"))
    if kind != "steps" or x.ndim == 0:
        return x.copy(order="F" if kind == "F" else "C")
    axes = rng.permutation(x.ndim)
    steps = [pick([1, 1, 1, 1, 2, 3, -1, -1, -2]) for _ in x.shape]
    gaps = [pick([0, 0, 0, 1, 2]) for _ in x.shape]
    full = np.zeros([x.shape[i] * abs(steps[i]) + gaps[i] for i in axes], x.dtype)
    view = full.transpose(np.argsort(axes))
    view = view[tuple(slice(p, p + n * abs(s), abs(s)) for p, n, s in zip(gaps, x.shape, steps))]
    view = view[tuple(slice(None, None, 1 if s > 0 else -1) for s in steps)]
    view[...] = x
    return view


def operand(char, shape, special=False):
    if chance(0.03) and shape:
        shape = list(shape)
        shape[int(rng.integers(len(shape)))] += 1
    return laid_out(values(char, shape, special), char in LONGDOUBLES)


def output(char, shape):
    if chance(0.2) and char not in BLAS and np.prod(shape, dtype=int) < 200:
        steps = [pick([0, 1, 2]) * np.dtype(char).itemsize for _ in shape]
        return as_strided(np.zeros(512, char), shape, steps)
    out = laid_out(values(char, shape), True)
    size = out.itemsize
    # NumPy's `zgemv` cuts the steps down to whole elements.
    return out if char not in BLAS or all(s % size == 0 for s in out.strides) else values(char, shape)


def types():
    a = pick("?bBhHiIlLqQefdgFDG" + 3 * BLAS)
    b = a if chance(0.8) else pick("?bBhHiIlLqQefdFD")
    return (a, a) if a in LONGDOUBLES else (a, b)


def call(name, *args, **kwargs):
    mutates = "out" if "out" in kwargs else ()
    g.case(name, FUNCTIONS[name], *args, mutates=mutates, **kwargs)


def call_quietly(name, *args):
    def quiet(*args):
        with np.errstate(all="ignore"):
            return FUNCTIONS[name](*args)

    g.case(name + "!", quiet, *args)


def gufunc():
    name = pick(["matmul", "matmul", "matmul", "matvec", "vecmat", "vecdot"])
    m, n, p = (pick(LENGTHS) for _ in range(3))
    a, b, o = {
        "matmul": ([m, n], [n, p], [m, p]),
        "matvec": ([m, n], [n], [m]),
        "vecmat": ([n], [n, p], [p]),
        "vecdot": ([n], [n], []),
    }[name]
    stack = [pick([1, 2, 3]) for _ in range(pick([0, 0, 1, 1, 2]))]
    first, second = ([d if chance(0.75) else 1 for d in stack] for _ in range(2))
    if chance(0.3):
        second = second[1:]
    ta, tb = types()
    x, y = operand(ta, first + a), operand(tb, second + b)
    kwargs = {}
    result = np.promote_types(ta, tb).char
    if chance(0.4) and result not in LONGDOUBLES:
        shape = list(np.broadcast_shapes(tuple(first), tuple(second))) + o
        char = result if chance(0.8) else pick("?bBhHiIlLqQefdFD")
        # NumPy's complex `vecmat` takes for granted that the result has no gaps.
        kwargs["out"] = values(char, shape) if name == "vecmat" else output(char, shape)
    elif chance(0.1) and name != "vecmat":
        kwargs["order"] = pick("CFAK")
    if chance(0.1) and result not in LONGDOUBLES:
        kwargs["casting"] = pick(["no", "equiv", "safe", "same_kind", "unsafe"])
    call(name, x, y, **kwargs)


def dot():
    name = pick(["dot", "dot", "inner"])
    na, nb = pick([0, 1, 2, 2, 2, 3, 4]), pick([0, 1, 2, 2, 2, 3, 4])
    lengths = LENGTHS if na + nb <= 4 else SHORT
    a, b = [pick(lengths) for _ in range(na)], [pick(lengths) for _ in range(nb)]
    if na and nb:
        b[-2 if nb > 1 and name == "dot" else -1] = a[-1]
    ta, tb = types()
    kwargs = {}
    if name == "dot" and chance(0.3):
        shape = np.dot(np.zeros(a), np.zeros(b)).shape
        char = np.promote_types(ta, tb).char
        kwargs["out"] = values(char, shape) if chance(0.85) else output(char, shape)
    x = operand(ta, a)
    y = x.T if chance(0.1) and x.ndim == 2 and not kwargs else operand(tb, b)
    call(name, x, y, **kwargs)


def others():
    ta, tb = types()
    name = pick(["vdot", "outer", "kron", "tensordot", "tensordot", "cross", "cross"])
    if name == "vdot":
        shape = [pick(SHORT) for _ in range(pick([0, 1, 2, 3]))]
        # NumPy hands operands that are not aligned to BLAS.
        x, y = (np.require(operand(t, s), requirements="A") for t, s in [(ta, shape), (tb, shape[::-1])])
        return call(name, x, y)
    if name in ("outer", "kron"):
        x, y = (operand(t, [pick(SHORT) for _ in range(pick([0, 1, 2, 3]))]) for t in (ta, tb))
        if name == "outer" and chance(0.4):
            return call(name, x, y, out=output(np.promote_types(ta, tb).char, (x.size, y.size)))
        return call(name, x, y)
    if name == "tensordot":
        a, b = ([pick([1, 2, 3]) for _ in range(pick([0, 1, 2, 3, 4]))] for _ in range(2))
        n = pick([0, 1, 1, 2, 3])
        axes = [[int(rng.integers(-len(s) - chance(0.1), max(len(s), 1))) for _ in range(n)] for s in (a, b)]
        for i, j in zip(*axes):
            if -len(a) <= i < len(a) and -len(b) <= j < len(b):
                b[j] = a[i]
        if chance(0.3):
            axes = pick([-2, 0, 1, 2, 3])
            if 0 < axes <= min(len(a), len(b)):
                b[:axes] = a[-axes:]
        return call(name, operand(ta, a), operand(tb, b), axes=axes)
    shape = [pick([1, 2, 3]) for _ in range(pick([0, 1, 2]))]
    a, b = [d if chance(0.8) else 1 for d in shape], shape[pick([0, 0, 1]) :]
    i, j = int(rng.integers(len(a) + 1)), int(rng.integers(len(b) + 1))
    a.insert(i, 3)
    b.insert(j, 3)
    axes = {"axisa": i - pick([0, len(a)]), "axisb": j, "axisc": int(rng.integers(-len(shape) - 2, len(shape) + 2))}
    return call(name, operand(ta, a), operand(tb, b), **axes)


def correlate():
    lengths = [0, 1, 1, 2, 3, 4, 5, 7, 8, 11, 12, 13, 30, 60]
    ta, tb = types()
    x, y = operand(ta, [pick(lengths)]), operand(tb, [pick(lengths)])
    call(pick(["correlate", "convolve", "correlate_old"]), x, y, pick(["valid", "same", "full"]))


def special():
    """Where infinities and NaN go in the products of complex numbers."""
    ta, tb = pick(BLAS), pick("FD")
    name = pick(["dot", "dot", "inner", "correlate", "convolve", "correlate_old", "matmul", "vecdot", "matvec", "vecmat"])
    n, rest = pick([1, 2, 3, 5, 9, 14]), []
    if name in ("correlate", "convolve", "correlate_old"):
        a, b, rest = [pick([1, 1, 2, 5, 12, 20])], [n], [pick(["valid", "same", "full"])]
    elif name in ("dot", "matmul"):
        a = [pick([1, 2, 4]) for _ in range(pick([0, 1, 1, 2]))] + [n]
        b = pick([[n], [n, 3], [n, 1], [2, n, 2]])
    else:
        matrix = pick([[], [1], [3]])
        a, b = {"vecmat": ([n], [n, 4]), "matvec": ([4, n], [n])}.get(name, (matrix + [n], matrix + [n]))
    call_quietly(name, operand(ta, a, True), operand(tb, b, True), *rest)


for make, count in [(gufunc, 900), (dot, 500), (others, 450), (correlate, 300), (special, 900)]:
    for _ in range(count):
        make()
# The copy of a read-only operand with one element has another step, and BLAS sees it then.
for name in ["correlate", "convolve", "correlate_old"]:
    long = np.array([complex(0, np.inf), 1, complex(-np.inf, 3), 2, complex(np.nan, 1), complex(3, np.inf)])
    for writeable in [True, False]:
        for x in [np.array([3j]), np.array([2 - 2j, 0])[:1], np.array([0, 1 + 3j])[::-1][:1]]:
            x = x.copy() if x.strides[0] > 0 else x
            x.flags.writeable = writeable
            for args in [(x, long), (long, x)]:
                call_quietly(name, *args, "full")
g.save()
