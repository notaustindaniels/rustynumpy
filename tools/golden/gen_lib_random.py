"""Random calls of the functions of numpy.lib that work on sets, differences, conditions and
special values, with all kinds of dtypes, layouts, options and extreme numbers.

`LIB_RANDOM="<seed> <number of cases>"` in the environment records others for a longer search,
products of complex numbers among them: replay those with RUSTYNUMPY_CPU=v2.
"""

import os

import golden
from golden import *  # must come before numpy
import numpy as np
from gen_lib_functions import Cases
from gen_lib_functions import piecewise
from random_views import random_view

seed, count = map(int, os.environ.get("LIB_RANDOM", "1 1500").split())
# NumPy multiplies complex numbers with fused operations where the CPU has them, and so does the
# port, but the results are recorded without them.
FUSED = "LIB_RANDOM" in os.environ
g = Cases("lib", "random", duplicates="skip")
rng = np.random.default_rng([seed, 77])
nan, inf = np.nan, np.inf

INTEGERS = "bBhHiIlLqQ"
PLAIN = [np.dtype(c) for c in "?" + INTEGERS + "efdFD" * 2] + [np.dtype(c) for c in (">i2", ">u4", ">i8", ">f4", ">f8", ">c8", ">c16", ">u2", ">f2")]
TEXTS = [np.dtype(c) for c in ("S2", "U2", ">U3", "S9")]
OBJECT = np.dtype("O")
TIMES = [np.dtype(c) for c in ("M8[s]", "m8[s]", ">M8[D]", "m8[7m]", "m8", "M8[as]", ">m8[Y]")]
RECORDS = [np.dtype("i4,f8"), np.dtype([("a", ">f4"), ("b", "S1", (2,))])]


def one_of(items):
    return items[int(rng.integers(0, len(items)))]


def maybe(p):
    return bool(rng.random() < p)


def any_dtype(plain=0.85):
    return one_of(PLAIN) if maybe(plain) else one_of(TEXTS + TIMES + TIMES + RECORDS + [OBJECT] * 3)


def numbers(dtype, n):
    """Numbers of one of several distributions."""
    native = dtype.newbyteorder("=")
    kind = int(rng.integers(0, 6))
    with np.errstate(all="ignore"):
        if dtype.kind == "O":
            out = np.empty(n, dtype)
            pool = [0, 1, -2, 7, 2.5, -0.5, 2**70, 1] if maybe(0.8) else [1, 2.0, True, None, "a"]
            for i, k in enumerate(rng.integers(0, len(pool), n)):
                out[i] = pool[k]
            return out
        if dtype.kind in "SU":
            return rng.choice(["", "a", "b", "ab", "aé"[: 1 if dtype.kind == "S" else 2], "Z"], n).astype(native)
        if dtype.names:
            out = np.zeros(n, native)
            for name in dtype.names:
                field = native[name]
                out[name] = rng.integers(0, 2, (n, *field.shape)).astype(field.base)
            return out
        if dtype.kind == "b":
            return rng.random(n) < rng.random()
        if kind == 0:  # special ones
            return rng.choice(special(native), n)
        if kind == 1:  # any bits
            if dtype.kind in "fc":
                x = rng.bytes(n * dtype.itemsize)
                x = np.frombuffer(x, native).copy()
                if dtype.kind == "c":  # NaNs whose signs and digits are not compared
                    x.real[np.isnan(x.real)] = nan
                    x.imag[np.isnan(x.imag)] = nan
                else:
                    x[np.isnan(x)] = nan
                return x
            return np.frombuffer(rng.bytes(n * dtype.itemsize), native).copy()
        if kind in (2, 3):  # few different ones
            x = rng.integers(0, 6, n) - (3 if dtype.kind != "u" and maybe(0.5) else 0)
            if dtype.kind in "mM":
                return x.view("i8").copy().view(native)
            x = x.astype(native)
            if dtype.kind == "c":
                x = x + rng.integers(-1, 2, n) * native.type(1j)
            if dtype.kind in "fc" and maybe(0.5):
                x[rng.random(n) < 0.3] = one_of([nan, inf, -inf, -0.0])
            return x.astype(native)
        if dtype.kind in "iumM":  # around one place
            info = np.iinfo("i8" if dtype.kind in "mM" else native)
            width = min(int(one_of([3, 40, 1000, 2**20])), int(info.max) - 1)
            low = int(rng.integers(info.min, info.max - width, dtype=info.dtype)) if maybe(0.6) else one_of([0, int(info.min), int(info.max) - width])
            x = np.array([low + int(k) for k in rng.integers(0, width + 1, n)], info.dtype)
            return x.view(native) if dtype.kind in "mM" else x
        x = rng.normal(size=n) * 10.0 ** rng.integers(-3, 4)
        if dtype.kind == "c":
            x = x + 1j * rng.normal(size=n)
        return x.astype(native)


def filled(shape_of, dtype):
    """The same view with other numbers in its memory."""
    if not shape_of.flags.writeable or shape_of.size == 0:
        return shape_of
    try:
        shape_of[...] = numbers(dtype, shape_of.size).reshape(shape_of.shape)
    except ValueError:
        pass
    return shape_of


def array(dtype=None, max_ndim=3, plain=0.85):
    dtype = any_dtype(plain) if dtype is None else dtype
    if maybe(0.4):
        n = int(rng.integers(0, 60)) if maybe(0.8) else int(rng.integers(60, 200))
        x = numbers(dtype, n).astype(dtype)
        return x[::-1] if maybe(0.1) else x
    v = random_view(rng, "V1" if dtype.names else dtype, max_ndim, broadcast=False)
    if dtype.names:
        return numbers(dtype, v.size).astype(dtype).reshape(v.shape)
    return filled(v, dtype)


def like(a, dtype=None):
    """Values that share many elements with the array."""
    n = int(rng.integers(0, 50))
    dtype = dtype or (a.dtype if maybe(0.6) else any_dtype())
    if a.size and maybe(0.7) and a.dtype.kind in "biufc" and dtype.kind in "biufc":
        with np.errstate(all="ignore"), np.testing.suppress_warnings() as s:
            s.filter(np.exceptions.ComplexWarning)
            return rng.choice(a.ravel(), n).astype(dtype)
    return numbers(dtype, n).astype(dtype)


def scalar():
    return one_of([0, 1, 2, -1, 3, 0.5, -1.5, 2.0, 1j, nan, inf, 300, 2**40, np.float32(0.3), np.int8(2), np.uint64(5), np.float16(2.5), np.float64(1e200), np.complex64(1 + 2j)])


def flags(*names, p=0.5):
    return {name: True for name in names if maybe(p)}


def axis_of(a, wrong=0.03):
    if a.ndim == 0 or maybe(wrong):
        return int(rng.integers(-4, 5))
    return int(rng.integers(-a.ndim, a.ndim))


def do_unique():
    a = array()
    options = flags("return_index", "return_inverse", "return_counts", p=0.4)
    if maybe(0.3):
        options["axis"] = axis_of(a)
    if maybe(0.3):
        options["equal_nan"] = False
    if maybe(0.3):
        options["sorted"] = False
    if a.dtype.kind == "c" and not a.dtype.isnative and ("axis" not in options or a.ndim == 1) and not any(k.startswith("return") for k in options):
        return
    g.call("unique", a, **options)


def do_sets():
    a = array(max_ndim=2)
    b = like(a)
    name = one_of(["union1d", "intersect1d", "setxor1d", "setdiff1d", "isin", "isin", "isin"])
    options = {}
    unique = maybe(0.3) and "O" not in (a.dtype.char, b.dtype.char)
    if any(x.dtype.kind == "c" and not x.dtype.isnative for x in (a, b)):
        return
    if a.dtype != b.dtype and {"M", "m"} & {a.dtype.kind, b.dtype.kind}:
        return  # NumPy crashes when it joins times that are too large for the other unit.
    if unique and name != "union1d":
        a, b = np.unique(a), np.unique(b)
        options["assume_unique"] = True
    if name == "intersect1d" and maybe(0.5):
        options["return_indices"] = True
    if name == "isin":
        options |= flags("invert")
        kind = one_of([None, None, "sort", "table"])
        if kind == "table" and b.dtype.kind in "iu" and b.size and 2**22 < int(b.max()) - int(b.min()) <= np.iinfo(b.dtype).max:
            kind = "sort"
        if kind:
            options["kind"] = kind
    g.call(name, a, b, **options)


def do_ediff1d():
    a = array()
    options = {k: like(a) if maybe(0.7) else scalar() for k in ("to_end", "to_begin") if maybe(0.4)}
    g.call("ediff1d", a, **options)


def do_diff():
    a = array()
    axis = axis_of(a)
    options = {}
    for name in ("prepend", "append"):
        if maybe(0.25):
            if maybe(0.5) or a.ndim == 0 or not -a.ndim <= axis < a.ndim:
                options[name] = scalar()
            else:
                shape = list(a.shape)
                shape[axis] = int(rng.integers(0, 3))
                dtype = a.dtype if maybe(0.5) else any_dtype()
                options[name] = numbers(dtype, int(np.prod(shape))).astype(dtype).reshape(shape)
    if maybe(0.5):
        options["n"] = int(rng.integers(0, 4))
    g.call("diff", a, axis=axis, **options)


def do_gradient():
    a = array()
    options = {}
    if maybe(0.5):
        options["edge_order"] = 2
    axes = range(a.ndim)
    if maybe(0.5) and a.ndim:
        options["axis"] = axis_of(a)
        axes = [options["axis"]]
    spacing = []
    kind = int(rng.integers(0, 4))
    if kind == 1:
        spacing = [scalar()]
    elif kind > 1:
        for axis in axes:
            n = a.shape[axis] if -a.ndim <= axis < a.ndim else 3
            if maybe(0.4):
                spacing.append(scalar())
            else:
                dtype = any_dtype(0.95)
                x = numbers(dtype, n)
                if maybe(0.6) and dtype.kind in "iufc":
                    x = np.sort(x)
                spacing.append(x.astype(dtype))
    if not FUSED and any(np.asarray(x).dtype.kind == "c" for x in spacing):
        return
    g.call("gradient", a, *spacing, **options)


def do_trapezoid():
    a = array()
    axis = axis_of(a)
    options = {"axis": axis}
    kind = int(rng.integers(0, 4))
    if kind == 0:
        options["dx"] = scalar()
    elif kind == 1 and -a.ndim <= axis < a.ndim:
        dtype = any_dtype(0.95)
        options["x"] = numbers(dtype, a.shape[axis]).astype(dtype)
    elif kind == 2:
        dtype = any_dtype(0.95)
        options["x"] = numbers(dtype, a.size).astype(dtype).reshape(a.shape)
    if not FUSED and a.dtype.kind == "c" and any(np.asarray(options.get(k, 0)).dtype.kind == "c" for k in ("x", "dx")):
        return
    g.call("trapezoid", a, **options)


def do_unwrap():
    a = array()
    options = {"axis": axis_of(a)}
    if maybe(0.6):
        options["period"] = one_of([4, 5, 360, 2.5, 1, 7.0, np.int16(6), np.float32(3), np.uint8(200), 0, -3, 1e300, 1000, nan, 2**62 + 1, np.int64(9)])
    if maybe(0.3):
        options["discont"] = scalar()
    g.call("unwrap", a, **options)


def do_unary():
    name = one_of(["angle", "sinc", "i0", "iscomplex", "isreal", "real_if_close", "asarray_chkfinite", "fix", "isposinf", "isneginf"])
    a = array()
    options = {}
    if name == "angle" and maybe(0.4):
        options["deg"] = True
    if name == "real_if_close" and maybe(0.5):
        options["tol"] = one_of([0, 1, 2, 1e3, 1e-3, 1e20, 0.5, nan, inf])
    if name in ("fix", "isposinf", "isneginf") and maybe(0.4):
        out = np.zeros(a.shape if maybe(0.9) else (2, *a.shape), one_of(["?", "f8", "f4", "e", "i4", ">f8", "D"]))
        g.call(name, a, out=out, mutates="out")
        return
    g.call(name, a, **options)


def do_nan_to_num():
    a = array()
    options = {k: scalar() if maybe(0.7) else like(np.zeros(a.shape[-1:] or 1))[: (a.shape or (1,))[-1]] for k in ("nan", "posinf", "neginf") if maybe(0.4)}
    if maybe(0.3) and a.flags.writeable:
        g.call("nan_to_num", a, copy=one_of([False, None]), mutates=0, **options)
    else:
        g.call("nan_to_num", a, **options)


def do_emath():
    name = one_of(["sqrt", "log", "log10", "log2", "arccos", "arcsin", "arctanh", "power", "logn"])
    # Complex functions of random digits are tested with their kernels.
    a = array(one_of([d for d in PLAIN if d.kind != "c"]))
    f = getattr(np.emath, name)
    if name in ("power", "logn"):
        b = scalar() if maybe(0.5) else np.asarray(one_of([d for d in PLAIN if d.kind != "c"]).type(2))
        g.call(name, a, b, fn=f)
    else:
        g.call(name, a, fn=f)


def shapes_for(shape):
    """A shape that can be broadcast to the given one."""
    shape = [n if maybe(0.8) else 1 for n in shape]
    return tuple(shape[int(rng.integers(0, len(shape) + 1)) if maybe(0.3) else 0 :])


def do_select():
    shape = tuple(int(n) for n in rng.integers(0, 5, int(rng.integers(0, 4))))
    n = int(rng.integers(1, 5))
    size = lambda s: int(np.prod(s, dtype=int))
    masks, choices = [], []
    for _ in range(n):
        s = shapes_for(shape)
        masks.append((rng.random(size(s)) < 0.4).reshape(s))
        s = shapes_for(shape)
        dtype = any_dtype(0.95)
        choices.append(scalar() if maybe(0.3) else numbers(dtype, size(s)).astype(dtype).reshape(s))
    if maybe(0.3):
        g.call("select", masks, choices)
    else:
        g.call("select", masks, choices, scalar())


def do_piecewise():
    a = array(plain=0.95)
    n = int(rng.integers(1, 4))
    masks = [rng.random(a.shape) < 0.4 for _ in range(n)]
    pieces = [scalar() if maybe(0.5) else one_of(["@negative", "@double", "@sum", "@first", "@half"]) for _ in range(n + maybe(0.5))]
    if not FUSED and a.dtype.kind == "c" and "@half" in pieces:
        return
    g.call("piecewise", a, masks, pieces, fn=piecewise)


KINDS = [do_unique] * 4 + [do_sets] * 5 + [do_ediff1d, do_diff, do_diff, do_gradient, do_gradient, do_gradient, do_trapezoid, do_unwrap, do_unwrap, do_unary, do_unary, do_nan_to_num, do_emath, do_select, do_piecewise]
if __name__ == "__main__":
    for _ in range(count):
        one_of(KINDS)()
    g.save()
