"""Golden cases for `dot`, `matmul` and the products related to them.

* `linear_dot` and `linear_matmul`: small integers of all types, whose products are exact in
  floating point too, in many shapes and memory layouts; special values; `out`; errors.
* `linear_random`: random numbers of floating point types. Where NumPy sums in the order of the
  elements the results are the same bit by bit; the names of the other cases end in `~`, because
  the rounding of BLAS depends on the CPU.
* `linear_times`: dates and time spans.
* `linear_objects`: arrays of objects.
* `linear_calls`: the operations on the elements of such arrays.
"""

import itertools

from golden import *  # must come before numpy
import numpy as np
from numpy._core import multiarray
from numpy.lib.stride_tricks import as_strided

INTEGERS = "bBhHiIlLqQ"
FLOATS = "efdg"
NUMBERS = "?" + INTEGERS + FLOATS + "FDG"
BLAS = "fdFD"
GUFUNCS = {name: getattr(np, name) for name in ["matmul", "matvec", "vecmat", "vecdot"]}
FUNCTIONS = {
    name: getattr(np, name)
    for name in ["dot", "inner", "vdot", "outer", "tensordot", "cross", "kron", "correlate", "convolve"]
} | {"correlate_old": multiarray.correlate}
LAYOUTS = ["C", "F", "reversed", "gaps", "gaps F", "broadcast", "unaligned", "swapped", "odd"]


# --- operands -----------------------------------------------------------------------------


def values(rng, dtype, shape, wide=False):
    """Small integers, or all integers of an integer type if `wide`."""
    dtype = np.dtype(dtype)
    if dtype.kind == "b":
        return rng.integers(0, 2, shape).astype(dtype)
    if dtype.kind in "iu" and wide:
        return sample(dtype, shape, rng)
    low = 0 if dtype.kind == "u" else -9
    x = np.asarray(rng.integers(low, 10, shape)).astype(dtype)
    if dtype.kind == "c":
        x = x + np.asarray(1j * rng.integers(-9, 10, shape)).astype(dtype)
    return np.asarray(x)


def laid_out(rng, x, layout):
    """The elements of `x` in a new array with this memory layout."""
    if layout == "C" or x.ndim == 0 and layout in ("F", "reversed", "gaps", "gaps F", "broadcast"):
        return x.copy()
    if layout == "F":
        return x.copy(order="F")
    if layout == "reversed":
        flip = tuple(slice(None, None, int(s)) for s in rng.choice([1, -1, -1], x.ndim))
        return x[flip].copy()[flip]
    if layout in ("gaps", "gaps F"):
        steps = [int(s) for s in rng.choice([1, 2, 2, 3], x.ndim)]
        full = np.zeros([n * s for n, s in zip(x.shape, steps)], x.dtype, order=layout[-1:].replace("s", "C"))
        view = full[tuple(slice(None, None, s) for s in steps)]
        view[...] = x
        return view
    if layout == "broadcast":
        # The first element of one axis for all.
        axis = int(rng.integers(0, x.ndim))
        first = x.take([0], axis) if x.shape[axis] else x
        first = first.copy()
        strides = [0 if i == axis and x.shape[axis] else s for i, s in enumerate(first.strides)]
        return as_strided(first, x.shape, strides)
    if layout == "swapped":
        return x.astype(x.dtype.newbyteorder(">"))
    if layout in ("unaligned", "odd"):
        # A field of a structure: not aligned, or at a distance that is no multiple of the size.
        pad = "u1" if layout == "unaligned" else "u4"
        if x.dtype.char in "gG":
            return x.copy()
        out = np.zeros(x.shape, np.dtype([("p", pad), ("x", x.dtype)]))
        out["x"] = x
        return out["x"]
    raise ValueError(layout)


def operand(rng, dtype, shape, layout=None, wide=False):
    if layout is None:
        layout = rng.choice(LAYOUTS, p=np.array([3, 3, 2, 3, 2, 1, 1, 1, 1]) / 17)
    return laid_out(rng, values(rng, dtype, shape, wide), layout)


def pair_of_types(rng):
    """Mostly the same type twice."""
    a = b = str(rng.choice(list(NUMBERS)))
    if rng.random() < 0.2:
        b = str(rng.choice(list(NUMBERS)))
        if "g" in (a, b) and {a, b} & {"F", "D"}:
            b = a  # complex128 holds a longdouble in the port
    return a, b


def lengths(rng, n, most=4):
    return [int(d) for d in rng.choice([0, 1, 2, 3, 4], n, p=[0.06, 0.2, 0.26, 0.26, 0.22])]


# --- dot and its relatives ------------------------------------------------------------------


def dot_shapes(rng, name):
    """Shapes for `dot` or `inner` that match."""
    na, nb = (int(n) for n in rng.choice([0, 1, 2, 3, 4], 2, p=[0.08, 0.25, 0.42, 0.15, 0.1]))
    a, b = lengths(rng, na), lengths(rng, nb)
    if na and nb:
        b[-2 if nb > 1 and name == "dot" else -1] = a[-1]
    return a, b


def dot_cases(g):
    rng = g.rng

    def call(name, *args, **kwargs):
        mutates = ("out",) if kwargs.get("out") is not None else ()
        return g.case(name, FUNCTIONS[name], *args, mutates=mutates, **kwargs)

    # Every type, with vectors and matrices in plain layouts.
    for dt in NUMBERS:
        for a, b in [((3,), (3,)), ((2, 3), (3,)), ((3,), (3, 2)), ((2, 3), (3, 4)), ((2, 2, 3), (2, 3, 2))]:
            call("dot", values(rng, dt, a, True), values(rng, dt, b, True))
        call("inner", values(rng, dt, (2, 3), True), values(rng, dt, (4, 3), True))
        call("vdot", values(rng, dt, (2, 3), True), values(rng, dt, (3, 2), True))
        x = values(rng, dt, (3, 4))
        call("dot", x, x.T)
        call("dot", x.T, x)
        call("inner", x, x)
        call("outer", values(rng, dt, (2, 2), True), values(rng, dt, 3, True))
        call("kron", values(rng, dt, (2, 2)), values(rng, dt, (1, 3)))
        call("tensordot", values(rng, dt, (2, 3, 2)), values(rng, dt, (3, 2, 2)), axes=([1, 0], [0, 1]))
        call("cross", values(rng, dt, (2, 3)), values(rng, dt, (2, 3)))
        for mode in ["valid", "same", "full"]:
            call("correlate", values(rng, dt, 5, True), values(rng, dt, 3, True), mode)
            call("correlate", values(rng, dt, 2, True), values(rng, dt, 5, True), mode)
            call("convolve", values(rng, dt, 5, True), values(rng, dt, 3, True), mode)
    # Random types, shapes and layouts.
    for i in range(700):
        name = "dot" if i % 4 else "inner"
        (ta, tb), (sa, sb) = pair_of_types(rng), dot_shapes(rng, name)
        wide = bool(rng.random() < 0.3) and np.promote_types(ta, tb).kind in "biu"
        a, b = operand(rng, ta, sa, wide=wide), operand(rng, tb, sb, wide=wide)
        kwargs = {}
        if name == "dot" and rng.random() < 0.3:
            shape = np.dot(np.zeros(sa), np.zeros(sb)).shape
            kwargs["out"] = values(rng, np.promote_types(a.dtype, b.dtype), shape)
        call(name, a, b, **kwargs)
    for _ in range(120):
        ta, tb = pair_of_types(rng)
        shape = lengths(rng, int(rng.integers(0, 4)))
        size = int(np.prod(shape, dtype=int))
        call("vdot", operand(rng, ta, shape), operand(rng, tb, [size] if rng.random() < 0.5 else shape))
    for _ in range(100):
        ta, tb = pair_of_types(rng)
        a = operand(rng, ta, lengths(rng, int(rng.integers(0, 4))))
        b = operand(rng, tb, lengths(rng, int(rng.integers(0, 4))))
        call("outer", a, b)
        call("kron", a, b)
    for _ in range(120):
        ta, tb = pair_of_types(rng)
        na, nb = int(rng.integers(0, 5)), int(rng.integers(0, 5))
        sa, sb = lengths(rng, na), lengths(rng, nb)
        n = int(rng.integers(0, min(na, nb, 3) + 1))
        if rng.random() < 0.4:
            sb[:n] = sa[na - n :]
            axes = n
        else:
            axes_a = rng.permutation(na)[:n].tolist()
            axes_b = rng.permutation(nb)[:n].tolist()
            for i, j in zip(axes_a, axes_b):
                sb[j] = sa[i]
            axes_a = [i - na if rng.random() < 0.3 else i for i in axes_a]
            axes = (axes_a, axes_b) if n != 1 or rng.random() < 0.5 else (axes_a[0], axes_b[0])
        call("tensordot", operand(rng, ta, sa), operand(rng, tb, sb), axes=axes)
    for _ in range(80):
        ta, tb = pair_of_types(rng)
        outer = lengths(rng, int(rng.integers(0, 3)))
        sa = [n if rng.random() < 0.8 else 1 for n in outer]
        sb = outer[int(rng.integers(0, len(outer) + 1)) :]
        kwargs = {}
        if rng.random() < 0.6:
            ia, ib = int(rng.integers(0, len(sa) + 1)), int(rng.integers(0, len(sb) + 1))
            kwargs = {"axisa": ia, "axisb": ib - len(sb) - 1, "axisc": int(rng.integers(-1, len(outer) + 1))}
        else:
            ia, ib = len(sa), len(sb)
        sa.insert(ia, 3)
        sb.insert(ib, 3)
        call("cross", operand(rng, ta, sa), operand(rng, tb, sb), **kwargs)
    call("cross", values(rng, "l", (2, 3, 2)), values(rng, "l", (2, 3, 2)), axis=1)
    for _ in range(200):
        ta, tb = pair_of_types(rng)
        name = str(rng.choice(["correlate", "convolve", "correlate_old"]))
        a = operand(rng, ta, int(rng.integers(1, 16)))
        b = operand(rng, tb, int(rng.integers(1, 16)))
        mode = ["valid", "same", "full", 0, 1, 2][int(rng.integers(0, 6))]
        call(name, a, b, mode)
    call("correlate", np.arange(3.0), np.arange(3.0))
    call("convolve", np.arange(3.0), np.arange(3.0))

    special_values(call)
    out_cases(g, call)
    dot_errors(call)
    numpy_tests(call)


def special_values(call):
    """Infinities, NaN, signed zeros and results that are too large."""
    inf, nan = np.inf, np.nan
    for dt in "efdg":
        big = np.finfo(dt).max if dt != "g" else np.finfo("d").max
        x = np.array([[inf, 1, -0.0], [nan, 2, 1], [-0.0, -0.0, -0.0]], dt)
        zeros = np.array([0.0, -0.0, 0], dt)
        for name in ["dot", "inner"]:
            for y in [x, x.T, x[0], x[1], x[2], zeros]:
                call(name, x, y)
                call(name, y, x)
        for a, b in itertools.product([x[0], x[1], x[2], zeros], repeat=2):
            call("dot", a, b)
            call("vdot", a, b)
            call("correlate", a, b, "full")
        # Numbers are not summed: signs of zero survive, unless there are several elements.
        for factor in [0.0, -0.0, 1.0, inf, nan]:
            for y in [x, x[2], x[2, :1], x[2:, :1], x[:, :1], x[:1], np.array(-0.0, dt)]:
                call("dot", y, np.array(factor, dt))
                call("dot", np.array([factor], dt), np.atleast_1d(y.T)[:1])
        if dt != "g":
            # Not both infinities in one sum: fused operations hide one of them.
            y = np.array([[big, big], [big, 1]], dt)
            for name in ["dot", "inner"]:
                call(name, y, y)
                call(name, y, y[0])
                call(name, y[0], y[0])
                call(name, y, np.array(4, dt))
            call("vdot", y, y)
            call("correlate", y[0], y[0], "full")
            call("outer", y, y)
    for dt in "FD":
        x = np.array([[complex(inf, 1), 1j, 0], [complex(1, nan), 2, 1], [complex(-0.0, -0.0)] * 3], dt)
        for y in [np.array(0j, dt), np.array(-0.0 + 0j, dt), np.array(2 - 1j, dt)]:
            for z in [x, x[0], x[1], x[2], x[2, :1]]:
                call("dot", z, y)
        call("dot", x[2], x[2])
        call("dot", x[1:], x)
        call("vdot", x[2], x[1])


def out_cases(g, call):
    rng = g.rng
    for dt in "ldDegO?":
        if dt == "O":
            continue
        x = values(rng, dt, (6, 3))
        a, b = x[:3], x[3:]
        call("dot", a, b, out=np.ones((3, 3), dt))
        # Overlap in all ways.
        for make in [
            lambda x: (x[:3], x[3:], x[:3]),
            lambda x: (x[:3], x[3:], x[3:]),
            lambda x: (x[:3], x[:3], x[:3]),
            lambda x: (x[:3], x[:3].T, x[:3]),
            lambda x: (x[:3], x[1:4], x[2:5]),
            lambda x: (x[:3], x[3], x[0]),
            lambda x: (x[0], x[1:4], x[1]),
            lambda x: (x[:3], x[0, 0:1].reshape(()), x[:3]),
            lambda x: (x[0], x[1], x[0, 1:2].reshape(())),
        ]:
            a, b, out = make(x.copy())
            call("dot", a, b, out=out)
    f8 = lambda *shape: np.zeros(shape)
    a, b = np.arange(6.0).reshape(2, 3), np.arange(12.0).reshape(3, 4)
    read_only = f8(2, 4)
    read_only.flags.writeable = False
    unaligned = laid_out(rng, f8(2, 4), "unaligned")
    outs = [
        f8(2, 4), f8(2, 5), f8(2), f8(4, 2), f8(4, 2).T, f8(2, 8)[:, ::2], f8(2, 8)[:, :4], f8(1, 2, 4),
        np.zeros((2, 4), "f"), np.zeros((2, 4), "l"), np.zeros((2, 4), ">d"), np.zeros((2, 4), "g"),
        read_only, unaligned, f8(4, 2).reshape(4, 2)[::-1][:2, :2],
    ]
    for out in outs:
        call("dot", a, b, out=out)
        call("dot", a.astype("l"), b.astype("l"), out=out)
    call("dot", a, 2.0, out=f8(2, 3))
    call("dot", a, 2.0, out=f8(2, 4))
    call("dot", a.astype("l"), 2, out=np.zeros((2, 3), "h"))
    call("dot", a.astype("l"), 2, out=np.zeros((3, 2), "l"))
    call("dot", a.astype("l"), 2, out=np.zeros((2, 3), "d"))
    call("dot", a[0], b[:, 0], out=f8())
    call("dot", a[0], b[:, 0], out=f8(1))
    call("dot", np.zeros((2, 0)), np.zeros((0, 3)), out=np.ones((2, 3)))
    call("dot", np.zeros((2, 0), "l"), np.zeros((0, 3), "l"), out=np.ones((2, 3), "l"))
    for out in [f8(6, 2), np.zeros((6, 2), "l"), np.zeros((6, 2), "D"), f8(2, 6), f8(2, 6).T, read_only]:
        call("outer", np.arange(6.0).reshape(2, 3), np.arange(2.0), out=out)


def dot_errors(call):
    shapes = [(), (1,), (2,), (3,), (0,), (1, 1), (2, 3), (3, 2), (1, 3), (2, 0), (2, 3, 4), (4, 3, 2)]
    for a, b in itertools.product(shapes, repeat=2):
        call("dot", np.ones(a), np.ones(b))
        call("dot", np.ones(a, "l"), np.ones(b, "l"))
        call("inner", np.ones(a), np.ones(b))
        call("vdot", np.ones(a, "l"), np.ones(b, "l"))
    for dt in "ld":
        x = np.ones((1,) * 34, dt)
        call("dot", x, x)
        call("dot", x[0], x)
        call("inner", x, x)
        call("kron", x, x)
        call("kron", np.ones((1,) * 32, dt), np.ones((1,) * 31, dt))
        call("outer", x, x)
        call("tensordot", x, x, axes=2)
        call("tensordot", x, x, axes=1)
    others = [
        np.array(["a", "b"]), np.array([b"a", b"b"]), np.array([b"ab", b"cd"], "V2"),
        np.array([(1,), (2,)], [("x", "i4")]),
    ]
    for x in others:
        call("dot", x, x)
        call("dot", x, x[0])
        call("vdot", x, x)
        call("inner", x, x)
        call("correlate", x, x)
        call("convolve", x, x)
        call("dot", x, x[:1])
        call("dot", x[:0], x[:0])
        call("dot", x, x, out=x.copy())
        call("cross", x, x)
    call("dot", others[0], np.array([1, 2]))
    # Common types that are not one of the two.
    for a, b in ["bB", "lL", "iF", "?e", "hf", "Qd", "LG", "gf", "eh", "qL", "lq", "ql", "gd"]:
        x, y = np.array([[1, 2], [3, 4]], a), np.array([1, 0], b)
        call("dot", x, y)
        call("vdot", y, y.astype(a))
        call("convolve", x[0], y)
    # Numbers.
    for a, b in itertools.product([True, 3, 2.5, 1j, 2**63, np.float32(2), np.int8(3), np.arange(3, dtype="f"), np.arange(2, dtype="b")], repeat=2):
        for name in ["dot", "inner", "vdot", "outer", "kron", "convolve"]:
            call(name, a, b)
    # correlate and convolve
    f = np.arange(4.0)
    for a, b in [(f, f[:0]), (f[:0], f), (f[:0], f[:0]), (f, f.reshape(2, 2)), (f.reshape(2, 2), f), (f.reshape(2, 2), f.reshape(2, 2)), (np.array(1.0), f), (f, np.array(2.0)), (np.zeros((0, 2)), f), (f, np.zeros((0, 2))), (f.reshape(1, 4), f[:1]), (np.zeros((1, 0)), f)]:
        for name in ["correlate", "convolve", "correlate_old"]:
            call(name, a, b, "full")
    for mode in ["v", "vali", "sa", "Full", "f", "", "x", "Valid", "FULL", "valide", -1, 3, 2**40]:
        call("correlate", f, f, mode)
        call("convolve", f, f, mode)
    call("convolve", f, f[:0], "bad")
    # tensordot
    x, y = np.arange(12).reshape(2, 3, 2), np.arange(12).reshape(3, 2, 2)
    for axes in [0, 1, 2, 3, 4, -1, -3, 100, (0, 0), (0, 1), (1, 0), (-2, -3), (3, 0), (0, 3), (-4, 0), (0, -4), ([0, 0], [1, 1]), ([0, 1], [1, 1]), ([0, -3], [1, 2]), ([0, 2], [1, -2]), ([0], [0, 1]), ([], []), ([], 0), ([1, 5], [1, 0]), ([1, 0], [0, 1]), (1, [0])]:
        call("tensordot", x, y, axes=axes)
        call("tensordot", x[:0], y[:, :0], axes=axes)
    # cross
    ones = lambda *shape: np.ones(shape)
    for a, b in [((), (3,)), ((3,), ()), ((2,), (2,)), ((2,), (3,)), ((3,), (2,)), ((4,), (3,)), ((2, 3), (3, 3)), ((2, 1, 3), (5, 3)), ((0, 3), (3,)), ((0,), (3,))]:
        call("cross", ones(*a), ones(*b))
    for kwargs in [
        {"axisa": 2}, {"axisa": -3}, {"axisb": 2}, {"axisb": -3}, {"axisc": 2}, {"axisc": -3}, {"axis": 2},
        {"axis": 0}, {"axisa": 1, "axis": 0}, {"axisa": 0, "axisb": 0}, {"axisa": 0}, {"axisc": 0}, {"axis": -1},
    ]:
        call("cross", np.arange(9.0).reshape(3, 3), np.arange(9.0)[::-1].reshape(3, 3), **kwargs)


def numpy_tests(call):
    """The cases of NumPy's own tests that are not among the others."""
    # TestDot
    for a, b in itertools.product([(), (1,), (1, 1)], repeat=2):
        call("dot", np.zeros(a), np.zeros(b))
    call("dot", np.ones((3, 1)), np.array([5.5]))
    call("dot", np.array([6.5]), np.ones((1, 3)))
    call("dot", np.array([1, 2, 3], ">f8"), np.zeros((3, 0)))
    a = np.array([[1, 2], [3, 4]])
    for x, y in itertools.product([a, a.copy(order="F")], repeat=2):
        call("dot", x, y)
    half = np.ones((), "e")
    call("dot", half, np.ones(5, "e"), out=np.zeros(5, "e"))
    # TestInner
    call("inner", np.zeros((1, 80)), np.zeros((1, 80)))
    for dt in INTEGERS + FLOATS + "FDG?":
        a = np.arange(24).reshape(2, 3, 4).astype(dt)
        b = np.arange(24, 48).reshape(2, 3, 4).astype(dt)
        call("inner", a, b)
        call("inner", a[0, 0], a[0, 0, ::-1])
        call("inner", a[0].T, a[0, :3, 1])
        call("inner", np.array(3, dt), a[0, 0])
    # test_regression.py: steps larger than the size, of other types and backwards
    a = np.zeros((9, 2))
    a[:, 1] = np.arange(9)
    call("dot", a[::-1, 1], a[:, 1])
    call("dot", np.arange(8.0)[::-2], np.arange(8.0)[1::2])
    x = np.array([[1, 5, 25, 125.0, 625]])
    y = np.array([[20.0], [160.0], [640.0], [1280.0], [1024.0]])
    call("dot", x, y[::-1].copy()[::-1])
    # TestCorrelate, TestConvolve
    x, y = np.arange(1.0, 6), np.array([-1.0, -2, -3])
    for a, b in [(x, y), (x, y[:-1]), (y, x), (x[::-1], y), (y, x[::-1]), (np.arange(1, 20)[::3], y)]:
        call("correlate", a, b, "full")
    call("correlate", np.array([-1, -2j, 3 + 1j]), np.array([1, 2, 3, 4 + 1j]), "full")
    call("correlate", np.ones(100), np.ones(3))
    call("convolve", np.ones(100), np.ones(3))
    # TestCross
    u, v = np.tile([1, 2, 3], (5, 1)), np.tile([4, 5, 6], (5, 1)).T
    call("cross", u, v, axisb=0)
    call("cross", v.T, u)
    call("cross", u, u)
    ones = np.ones((10, 3, 5, 7), "b"), np.ones((5, 7, 3), "b")
    call("cross", *ones, axisa=1, axisc=2)
    call("cross", *ones, axisa=-5, axisb=2)
    call("cross", *ones, axisa=1, axisb=-4)
    u, v = np.array([[195, 8, 9]], np.uint8), np.array([250, 166, 68], np.int32)
    call("cross", u, v)
    call("cross", v, u)
    # TestKron, TestTensordot
    a = np.array([[1, 2], [3, 4]])
    for b in [np.array(1), np.array([3]), np.array([[[1]], [[2]]])]:
        call("kron", a, b)
        call("kron", b, a)
    for sa, sb in [((1, 2, 3), (4, 5, 6)), ((2, 2), (2, 2, 2)), ((1, 0), (1, 1)), ((2, 0, 0, 2), (2, 0, 2))]:
        call("kron", np.ones(sa), np.ones(sb))
    call("tensordot", np.zeros((3, 0)), np.zeros((0, 4)), axes=(1, 0))
    call("tensordot", np.array(1), np.array(1), axes=([], []))


# --- generalized ufuncs -----------------------------------------------------------------------


def gufunc_shapes(rng, name):
    """Core shapes of both operands and of the result, and stacks of them that match."""
    m, n, p = lengths(rng, 3)
    if name == "matmul":
        a, b, out = [m, n], [n, p], [m, p]
        if rng.random() < 0.2:
            a, out = [n], [p]
        if rng.random() < 0.2:
            b, out = [n], out[:-1]
    elif name == "matvec":
        a, b, out = [m, n], [n], [m]
    elif name == "vecmat":
        a, b, out = [n], [n, p], [p]
    else:
        a, b, out = [n], [n], []
    stack = lengths(rng, int(rng.choice([0, 1, 2], p=[0.45, 0.35, 0.2])))
    sa = [d if rng.random() < 0.8 else 1 for d in stack]
    sb = [d if rng.random() < 0.8 else 1 for d in stack][int(rng.integers(0, len(stack) + 1)) :]
    if name == "matmul" and len(a) == 1:
        sa = []
    if name == "matmul" and len(b) == 1:
        sb = []
    stack = list(np.broadcast_shapes(tuple(sa), tuple(sb)))
    return sa + a, sb + b, stack + out


def matmul_cases(g):
    rng = g.rng

    def call(name, *args, **kwargs):
        mutates = ("out",) if kwargs.get("out") is not None else ()
        return g.case(name, GUFUNCS[name], *args, mutates=mutates, **kwargs)

    for name, dt in itertools.product(GUFUNCS, NUMBERS):
        for wide in [False, True]:
            for _ in range(3):
                a, b, _out = gufunc_shapes(rng, name)
                call(name, values(rng, dt, a, wide), values(rng, dt, b, wide))
        square = values(rng, dt, (3, 3), True)
        call(name, square, square)
        call(name, square, square.T)
    for i in range(900):
        name = ["matmul", "matmul", "matmul", "matvec", "vecmat", "vecdot"][i % 6]
        (ta, tb), (sa, sb, so) = pair_of_types(rng), gufunc_shapes(rng, name)
        wide = bool(rng.random() < 0.3) and np.promote_types(ta, tb).kind in "biu"
        a, b = operand(rng, ta, sa, wide=wide), operand(rng, tb, sb, wide=wide)
        kwargs = {}
        if rng.random() < 0.4:
            dt = np.promote_types(ta, tb)
            if rng.random() < 0.2:
                dt = np.promote_types(dt, str(rng.choice(list("dD"))))
            layout = str(rng.choice([x for x in LAYOUTS if x != "broadcast"]))
            kwargs["out"] = laid_out(rng, values(rng, dt, so), layout)
            if name == "vecmat" and dt.char in "FD" and kwargs["out"].strides[-1] != dt.itemsize:
                # NumPy lets BLAS write to the wrong elements.
                kwargs["out"] = values(rng, dt, so)
        call(name, a, b, **kwargs)
    # Results whose elements coincide.
    for dt in "ldD":
        a, b = values(rng, dt, (3, 4)), values(rng, dt, (4, 2))
        out = as_strided(np.zeros(2, dt), (3, 2), (0, np.dtype(dt).itemsize))
        call("matmul", a, b, out=out)
        out = as_strided(np.zeros(4, dt), (3, 2), (np.dtype(dt).itemsize,) * 2)
        call("matmul", a, b, out=out)
        if dt in BLAS:
            continue  # BLAS refuses, and the result stays as it was
        out = as_strided(np.zeros(1, dt), (3,), (0,))
        call("matvec", a, b[:, 0], out=out)
        call("vecmat", b[:3, 0], a[:, :3], out=out)
    # Overlap with the operands.
    for dt in "hdF":
        x = values(rng, dt, (5, 4, 4))
        for make in [
            lambda x: ("matmul", x[:3], x[1:4], x[:3]),
            lambda x: ("matmul", x[:3], x[1:4], x[2:]),
            lambda x: ("matmul", x[0], x[0].T, x[0]),
            lambda x: ("matmul", x[0], x[0], x[0].T),
            lambda x: ("matvec", x[0], x[1, 0], x[0, :, 0]),
            lambda x: ("matvec", x[:2], x[2, :2], x[2, :2]),
            lambda x: ("vecmat", x[2, :2], x[:2], x[2, :2]),
            lambda x: ("vecdot", x[0], x[1], x[0, 0]),
        ]:
            name, a, b, out = make(x.copy())
            call(name, a, b, out=out)
    keywords(rng, call)
    matmul_special(call)
    matmul_errors(call)


def keywords(rng, call):
    a = np.arange(60).reshape(3, 4, 5)
    call("matmul", a, a, axes=[(-2, -1), (-1, -2), (1, 2)])
    call("matmul", a, a, axes=[(-2, -1), (-1, -2), (0, 1)])
    call("matmul", a, np.arange(3), axes=[(1, 0), (0,), (0,)])
    call("matmul", a, a, axes=[(-2, -1), (-1, -2)])
    call("matmul", a, np.arange(5), axes=[(-2, -1), (0,), (0,)])
    x, y = np.arange(6).reshape(2, 3), np.arange(3).reshape(1, 3)
    call("vecdot", x, y)
    call("vecdot", x.T, y.T, axis=-2)
    call("vecdot", x.T, y.T, axis=0, keepdims=True)
    call("vecdot", x, y, axis=2)
    call("matmul", x, y, axis=0)
    call("matmul", x, y, keepdims=True)
    call("matvec", x, y)
    call("matvec", x.T, y.T, axes=[(-1, -2), -2, -1])
    call("vecmat", y.T, x.T, axes=[-2, (-2, -1), 0])
    for dt in "fdDO":
        if dt != "O":
            call("matmul", x, x.T, dtype=np.dtype(dt))
    call("matmul", x.astype("d"), x.T, dtype=np.dtype("l"))
    call("matmul", x.astype("d"), x.T, dtype=np.dtype("l"), casting="unsafe")
    call("matmul", x, x.T, order="F")
    call("matmul", x[None], x.T, order="F")
    complex_x = np.array([1, 2j, 3]), np.array([1, 2, 3.0])
    for u, v in [complex_x, complex_x[::-1]]:
        call("vecdot", u, v)
        call("vecmat", u, v.reshape(3, 1))
        call("matvec", u.reshape(1, 3), v)
        call("matmul", u.reshape(1, 3), v.reshape(3, 1))


def matmul_special(call):
    inf, nan = np.inf, np.nan
    for dt in FLOATS + "FD":
        # What infinities do to NaN, and signs of complex zeros, depend on the kernels of BLAS.
        first, zero = (2 if dt in BLAS else nan), (0.0 if dt in "FD" else -0.0)
        x = np.array([[inf, 1, zero], [first, 2, 1], [zero, zero, zero]], dt)
        minus = np.full((2, 3), zero, dt)
        ones = np.ones((3, 3), dt)
        zeros = np.zeros((3, 3), dt)
        for name in GUFUNCS:
            for a, b in [(ones, x), (x, ones), (zeros, x), (minus, ones), (minus[0], x), (ones, minus.T), (minus, x)]:
                if name in ("matvec", "vecdot") and b.shape[0] == 3:
                    b = b.T
                if a is x and dt in BLAS:
                    continue  # BLAS reports an invalid operation where there is none
                if name == "vecmat" and a.shape[0] == 2:
                    a = a[:1]
                call(name, a, b)
        if dt in "efd":
            big = np.finfo(dt).max
            y = np.array([[big, big], [big, 1]], dt)
            for name in GUFUNCS:
                call(name, y, y)
            call("matmul", y[0], y)
            call("matmul", y[:, :1], y[:1])
        # Only elements that count are looked at.
        if dt != "g":
            z = np.full((6, 6), nan, dt)
            z[1:4, 1:4] = np.arange(9).reshape(3, 3)
            call("matmul", z[1:4, 1:4], z[1:4, 1:4])
            call("matmul", z[1:4, 1:4], z[1:4, 1:4].T)
            call("matmul", z[1:4, 1:4], z[1:4, 1])
            call("matmul", ones[:2], ones, out=np.full((2, 3), nan, dt))
            call("matmul", ones[:, :0], ones[:0], out=np.full((3, 3), nan, dt))
            call("matmul", ones, ones[0], out=np.full(3, nan, dt))


def matmul_errors(call):
    shapes = [((1,), (2,)), ((2, 1), (2,)), ((2,), (1, 2)), ((1, 2), (3, 1)), ((1,), ()), ((), (1,)), ((1, 1), ()), ((), (1, 1)), ((2, 2, 1), (3, 1, 2)), ((1, 1), (2, 1, 1)), ((2, 1, 1), (1, 1)), ((0, 3), (3, 0)), ((3, 0), (0, 3)), ((0,), (0,)), ((2, 0), (0,)), ((0, 2, 2), (2, 2))]
    for a, b in shapes:
        for name in GUFUNCS:
            for dt in "ld":
                call(name, np.ones(a, dt), np.ones(b, dt))
    a, b = np.ones((5, 2)), np.array([[1.0, 3], [5, 7]])
    v = np.array([1.0, 3])
    for out in [
        np.zeros((5, 2)), np.zeros((5, 2), "i4"), np.zeros((5, 2), "D"), np.zeros((5, 2), "f"), np.ones((5, 2, 2))[..., 0],
        np.ones((10, 2))[::2], np.ones((2, 5)).T, np.ones((5, 3)), np.ones((3, 5, 2)), np.ones(2),
    ]:
        call("matmul", a, b, out=out)
    call("matmul", a, v, out=np.ones((5, 2, 2))[:, 0, 0])
    call("matmul", v, a.T, out=np.ones((5, 2, 2))[:, 0, 0])
    call("matmul", b.T, a.T, out=np.ones((5, 2)).T)
    call("matmul", np.ones((0, 1, 1)), np.ones((0, 1, 1)), out=np.ones((1, 1, 1)))
    for x in [np.array(["a", "b"]), np.array([b"ab", b"cd"], "V2")]:
        for name in GUFUNCS:
            call(name, np.ones((2, 2)), np.stack([x, x]))
        call("matmul", x, x)
    for x, y in [(2, v), (v, 2), (np.int8(5), np.int8(5)), (2.0, 3.0)]:
        call("matmul", x, y)
    call("vecdot", v, 1.0)
    # test_dot_equivalent
    m1, m2 = np.arange(15.0).reshape(5, 3), np.arange(21.0).reshape(3, 7)
    m3 = np.arange(30.0).reshape(5, 6)[:, ::2]
    vc, vr, m0 = np.arange(10.0), np.arange(6.0), np.zeros((3, 0))
    for x, y in [
        (m1, m2), (m2.T, m1.T), (m2.T.copy(), m1.T), (m1, m1.T), (m1.T, m1), (m1, m3.T), (m3, m1.T), (m3, m3.T),
        (m3.T, m3), (m3, m2), (m2.T, m3.T), (m2.T.copy(), m3.T), (m1, vr[:3]), (vc[:5], m1), (m1.T, vc[:5]),
        (vr[:3], m1.T), (m1, vr[::2]), (vc[::2], m1), (m1.T, vc[::2]), (vr[::2], m1.T), (m3, vr[:3]), (vc[:5], m3),
        (m3.T, vc[:5]), (vr[:3], m3.T), (m3, vr[::2]), (vc[::2], m3), (m3.T, vc[::2]), (vr[::2], m3.T), (m0, m0.T),
        (m0.T, m0), (m1, m0), (m0.T, m1.T),
    ]:
        call("matmul", x, y)
        call("matmul", x.copy(), y.copy())
    # test_vecmatvec_identity
    matrix = np.array([[1.0 + 1j, 0.5, -0.5j], [0.25, 2j, 0.0], [4.0, 0.0, -1j]])
    for vec in [np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), np.array([[1.0, 2j, 3.0], [4.0, 5.0, 6j]])]:
        for m in [np.eye(3), matrix]:
            call("matvec", m, vec)
            call("vecmat", vec, m)
    # test_matvec_vecmat_out
    x = np.arange(18.0).reshape(2, 3, 3)
    y = np.arange(6.0).reshape(2, 3)
    call("matvec", x, y, out=y)
    call("vecmat", y.copy(), x, out=y)
    # test_matmul_bool: any byte but 0 is true
    x = np.array([[2, 0], [255, 1]], "u1").view("?")
    for name in GUFUNCS:
        call(name, x, x)
    # TestMatmulInplace
    shapes = [((3,), (3,)), ((3, 3), (3,)), ((3,), (3, 3)), ((3, 3), (3, 1)), ((1, 3), (3, 3)), ((3, 3, 3), (1, 3, 1)), ((3, 3, 3), (1, 3, 3)), ((1, 3, 3), (3, 3, 3)), ((3, 1, 3), (3, 3, 3))]
    for sa, sb in shapes:
        x, y = np.arange(np.prod(sa)).reshape(sa).astype("d"), np.arange(np.prod(sb)).reshape(sb)
        axes = [(-2, -1), (-2, -1), (-2, -1)] if len(sa) > 1 else None
        kwargs = {"axes": axes} if axes else {}
        call("matmul", x, y, out=x, **kwargs)


# --- rounding -----------------------------------------------------------------------------------


def random_floats(rng, dtype, shape):
    dtype = np.dtype(dtype)
    x = rng.standard_normal(shape)
    if dtype.kind == "c":
        x = x + 1j * rng.standard_normal(shape)
    if dtype.char in "gG":
        # What fits into a float64 with room for all sums and products.
        return np.asarray(np.round(x * 2**10) / 2**10).astype(dtype)
    return np.asarray(x).astype(dtype)


def random_cases(g):
    rng = g.rng

    def call(name, *args, exact, **kwargs):
        fn = (GUFUNCS | FUNCTIONS)[name]
        return g.case(name if exact else name + "~", fn, *args, **kwargs)

    # Half and longdouble, and what BLAS does not get to see: negative steps of vectors.
    for dt in "egG":
        for sa, sb in [((9,), (9,)), ((3, 20), (20, 3)), ((4, 7), (7,)), ((7,), (7, 4)), ((2, 3, 9), (9, 2))]:
            a, b = random_floats(rng, dt, sa), random_floats(rng, dt, sb)
            call("dot", a, b, exact=True)
            call("matmul", a, b, exact=True)
            call("matmul", a[..., ::-1], b[::-1], exact=True)
        x, y = random_floats(rng, dt, (3, 9)), random_floats(rng, dt, (3, 9))
        for name in ["vecdot", "vdot", "inner"]:
            call(name, x, y, exact=True)
        for mode in ["valid", "same", "full"]:
            call("correlate", x[0], y[0, :5], mode, exact=True)
            call("convolve", x[0], y[0, :5], mode, exact=True)
    for dt in BLAS:
        backwards = random_floats(rng, dt, (4, 25))[:, ::-1]
        forwards = random_floats(rng, dt, (25, 3))
        call("matmul", backwards[0], forwards, exact=True)
        call("matmul", forwards.T, backwards[1], exact=True)
        call("matmul", backwards[0], forwards[:, 0], exact=True)
        call("matvec", backwards, backwards[1], exact=True)
        call("matvec", backwards, forwards[:, 0], exact=True)
        call("vecmat", backwards[0], forwards, exact=True)
        call("vecdot", backwards, forwards.T[:, None], exact=True)
        call("vecdot", backwards, backwards, exact=True)
        call("matmul", backwards[:, :1], forwards[:1], exact=True)
        call("matmul", backwards[:1, :1], forwards[:1], exact=True)
        call("matmul", backwards[:, :1], forwards[:1, :1], exact=True)
        gaps = random_floats(rng, dt, (6, 50))[::2, ::2]
        call("matvec", gaps, forwards[:, 0], exact=False)
        call("dot", gaps, forwards[:, 0], exact=False)
        if dt in "fd":
            # small_correlate
            for n in [1, 2, 7, 11]:
                call("correlate", random_floats(rng, dt, 400), random_floats(rng, dt, n), "valid", exact=True)
                call("convolve", random_floats(rng, dt, 300), random_floats(rng, dt, n), "valid", exact=True)
        call("correlate", random_floats(rng, dt, 40), random_floats(rng, dt, 12), "same", exact=False)
        call("correlate", random_floats(rng, dt, 5), random_floats(rng, dt, 30), "full", exact=False)
        call("convolve", random_floats(rng, dt, 40), random_floats(rng, dt, 12), "full", exact=False)
    # BLAS.
    for i in range(160):
        dt = BLAS[i % 4]
        m, n, p = (int(k) for k in rng.integers(1, 18, 3))
        a = laid_out(rng, random_floats(rng, dt, (m, n)), str(rng.choice(["C", "F", "gaps", "reversed"])))
        b = laid_out(rng, random_floats(rng, dt, (n, p)), str(rng.choice(["C", "F", "gaps", "reversed"])))
        kind = i // 4 % 8
        if kind < 3:
            call(["matmul", "dot", "matmul"][kind], a, b, exact=False)
        elif kind == 3:
            call("matmul", a, a.T, exact=False)
        elif kind == 4:
            call("dot", a.T, a, exact=False)
        elif kind == 5:
            call("vecmat", b[:, 0], b, exact=False)
        elif kind == 6:
            call("vecdot", a, a[::-1], exact=False)
        else:
            call("vdot", a, a.copy(order="F"), exact=False)
    for dt in BLAS:
        a, b = random_floats(rng, dt, (3, 4, 5)), random_floats(rng, dt, (2, 5, 3))
        call("dot", a, b, exact=False)
        call("dot", a, b.transpose(1, 0, 2)[:, 0], exact=False)
        call("tensordot", a, b, axes=([2, 0], [1, 2]), exact=False)
        call("inner", a, a[1], exact=False)
        call("dot", a[..., ::-1], b, exact=True)
        call("dot", a[0], random_floats(rng, dt, ()), exact=dt in "fd")
        call("cross", a[..., :3], a[1, 2, :3], exact=dt in "fd")
        call("outer", a[0], b[0, 0], exact=dt in "fd")
    # Large enough for blocks and threads.
    x = rng.integers(-3, 4, (90, 70)).astype("d")
    call("matmul", x, x.T, exact=True)
    call("dot", x.T.astype("f"), x.astype("f"), exact=True)


# --- dates and time spans --------------------------------------------------------------------------


def time_cases(g):
    def call(name, *args, **kwargs):
        return g.case(name, (GUFUNCS | FUNCTIONS)[name], *args, **kwargs)

    dates = np.array([1, 2], "M8[s]")
    for name in ["dot", "vdot", "inner", "correlate", "convolve", "cross", "vecdot", "matmul"]:
        call(name, dates, dates)
        call(name, dates, np.array([1, 2], "m8[s]"))
        call(name, dates[:0], dates[:0])
        call(name, dates.astype("m8[s]"), dates.astype("m8[s]"))
    for name in GUFUNCS:
        call(name, np.ones((2, 2)), np.stack([dates, dates]))
        call(name, np.ones((2, 2)), np.stack([dates, dates]).astype("m8[s]"))
    call("dot", dates, dates[0])
    call("dot", dates, dates[:1])
    call("dot", dates, dates, out=dates.copy())
    spans = np.array([[1, -2], [3, 2**40]], "m8[s]")
    for other in [np.array([5, 7]), np.array([True, True]), spans, spans.astype("m8[ms]"), np.array(3)]:
        for name in ["dot", "inner", "vdot"]:
            call(name, spans, other)
            call(name, other, spans)
        call("correlate", spans[0], other.ravel(), "full")


# --- objects -------------------------------------------------------------------------------------


def object_cases(g):
    rng = g.rng

    def call(name, *args, **kwargs):
        fn = (GUFUNCS | FUNCTIONS)[name]
        mutates = ("out",) if kwargs.get("out") is not None else ()
        return g.case(name, fn, *args, mutates=mutates, **kwargs)

    for name in list(GUFUNCS) * 12:
        a, b, _ = gufunc_shapes(rng, name)
        call(name, sample("O", a, rng), sample("O", b, rng))
    for _ in range(40):
        for name in ["dot", "inner"]:
            a, b = dot_shapes(rng, name)
            call(name, sample("O", a, rng), sample("O", b, rng))
    x = sample("O", (3, 3), rng)
    call("dot", x, x, out=sample("O", (3, 3), rng))
    call("dot", x, x, out=x)
    call("dot", x, np.arange(9).reshape(3, 3))
    call("vdot", x, x)
    call("vdot", np.array([1j, 2], object), np.array([1, 2j]))
    call("vecdot", np.array([1j, 2], object), np.array([1, 2j]))
    call("vecmat", np.array([1j, 2], object), np.array([[1, 2j], [3, 4]]))
    call("matvec", np.array([[1j, 2]], object), np.array([1, 2j]))
    call("matmul", x, x, out=sample("O", (3, 3), rng))
    empty = np.zeros((2, 0), object)
    for a, b in [(empty, empty.T), (empty, empty[0]), (empty[0], empty[0]), (empty[0], empty.T)]:
        for name in ["dot", "inner", "vdot", "matmul", "vecdot", "matvec", "vecmat"]:
            call(name, a, b)
    texts = np.array(["1", "2"], dtype=object)
    none = np.array([None, 1], dtype=object)
    for a, b in [(texts, texts), (texts, np.array([2, 3])), (none, none), (none, np.array([1, 2])), (np.array([1, 2], object), texts)]:
        for name in ["dot", "vdot", "vecdot", "matmul", "outer", "convolve", "correlate"]:
            call(name, a, b)
    for name in ["correlate", "convolve", "correlate_old"]:
        for mode in ["valid", "same", "full"]:
            call(name, sample("O", 5, rng), sample("O", 3, rng), mode)
            call(name, sample("O", 2, rng), sample("O", 4, rng), mode)
    a, letters = np.arange(1, 9).reshape(2, 2, 2), np.array([["a", "b"], ["c", "d"]], object)
    for axes in [2, 1, 0, (0, 1), (2, 1), ((0, 1), (0, 1)), ((2, 1), (1, 0))]:
        call("tensordot", a, letters, axes=axes)
    call("kron", sample("O", (2, 2), rng), sample("O", 3, rng))
    call("cross", sample("O", (2, 3), rng), sample("O", 3, rng))
    call("outer", texts, np.array([1, 2, 3]))
    # Types without a common one.
    record = np.array([(1,)], [("a", "i4")])
    for other in [np.array([1.0]), np.array([(1,)], [("b", "f4")]), 1.0]:
        for name in ["dot", "inner"]:
            call(name, record, other)
    call("dot", np.array(["a"]), np.array([1], "m8[s]"))
    call("dot", np.array([1, 2], "M8[s]"), np.array([1, 2]))
    call("dot", 2**70, 3)
    call("inner", np.float64(1.0), np.array((1, 1), dtype="i,i"))


class Letter:
    """Writes down how it is calculated with."""

    log = []

    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return self.name

    def __mul__(self, other):
        return Letter(f"{self}{other}")

    __rmul__ = lambda self, other: Letter(f"{other}{self}")

    def __add__(self, other):
        self.log.append(f"{self}+{other}")
        return Letter(f"({self}+{other})")

    def conjugate(self):
        return Letter(f"{self}'")


def object_calls():
    """Which operations take place in which order, for the functions that are no ufuncs."""

    def array(first, shape):
        out = np.empty(shape, object)
        for i in range(out.size):
            out.reshape(-1)[i] = Letter(chr(ord(first) + i))
        return out

    for name, sa, sb, *rest in [
        ("dot", [2, 2], [2, 2]), ("dot", [2], [2]), ("dot", [2], [2, 3]), ("dot", [3, 2], [2]), ("dot", [1, 1], [1]),
        ("dot", [2, 1, 2], [1, 2, 2]), ("dot", [1, 2, 2], [2, 2, 2]), ("dot", [2, 2], [2, 2, 2]), ("dot", [2], [2, 2, 1]),
        ("inner", [2, 2], [2, 2]), ("inner", [2], [3, 2]), ("vdot", [2], [2]), ("vdot", [2, 2], [4]), ("vdot", [0], [0]),
        ("dot", [2, 0], [0, 2]), ("dot", [0], [0]), ("dot", [0, 2], [2, 0]), ("dot", [0], [0, 2]), ("inner", [0], [0]),
        ("correlate", [3], [2], "full"), ("correlate", [2], [3], "full"), ("correlate", [2], [4], "same"),
        ("correlate", [4], [2], "valid"), ("convolve", [4], [3], "full"), ("convolve", [2], [3], "same"),
        ("correlate_old", [2], [3], "full"), ("tensordot", [2, 2], [2, 2]),
    ]:
        Letter.log.clear()
        result = np.asarray(FUNCTIONS[name](array("a", sa), array("m", sb), *rest), object)
        yield {
            "op": name, "a": sa, "b": sb, "mode": (rest or [None])[0], "shape": list(result.shape),
            "result": [repr(x) for x in result.ravel()], "sums": list(Letter.log),
        }


write_records("core", "linear_calls", object_calls())
for topic, cases in [
    ("linear_dot", dot_cases),
    ("linear_matmul", matmul_cases),
    ("linear_random", random_cases),
    ("linear_times", time_cases),
    ("linear_objects", object_cases),
]:
    g = Golden("core", topic, duplicates="skip")
    cases(g)
    g.save()
