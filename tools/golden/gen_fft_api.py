"""Golden cases for the transforms of numpy.fft and the ufuncs of numpy.fft._pocketfft_umath."""

from golden import *  # must come before numpy
import numpy as np
from numpy.fft import _pocketfft_umath as umath

ONE = ["fft", "ifft", "rfft", "irfft", "hfft", "ihfft"]
MANY = ["fftn", "ifftn", "rfftn", "irfftn"]
TWO = ["fft2", "ifft2", "rfft2", "irfft2"]
REAL_INPUT = ("rfft", "ihfft", "rfftn", "rfft2")
REAL_OUTPUT = ("irfft", "hfft", "irfftn", "irfft2")
NORMS = [None, "backward", "ortho", "forward"]
REAL = BOOL + INTEGERS + FLOATS + LONGLONGS
NUMBERS = REAL + COMPLEX
DEFAULT = object()


def call(g, name, *args, **kwargs):
    kwargs = {k: v for k, v in kwargs.items() if v is not DEFAULT}
    return g.case(name, getattr(np.fft, name), *args, **kwargs)


def axis_of(axis):
    return -1 if axis is DEFAULT else axis


def dtype_for(name, rng):
    return rng.choice(REAL if name in REAL_INPUT else NUMBERS)


def small(dtype, shape, rng):
    """Like `sample`, but with few bits, which makes golden files small, half of the time."""
    if rng.random() < 0.4:
        return sample(dtype, shape, rng)
    a = np.asarray(rng.integers(-9, 10, shape))
    if dtype.kind == "c":
        a = a + 1j * rng.integers(-9, 10, shape)
    return np.asarray(a).astype(dtype)


# --- one axis -------------------------------------------------------------------------------

g = Golden("fft", "fft_lengths")
rng = g.rng
# Every number of points, with less, as many and more points in the input.
for n in [*range(1, 41), 43, 47, 49, 53, 59, 61, 64, 67, 77, 81, 97, 101, 105, 121, 125, 128]:
    for name in ONE:
        dtype = dtype_for(name, rng)
        points = n // 2 + 1 if name in REAL_OUTPUT else n
        call(g, name, small(dtype, points, rng), n=n)
        short = int(rng.integers(0, points)) if name not in REAL_OUTPUT else int(rng.integers(1, points + 1))
        norm = NORMS[rng.integers(4)]
        call(g, name, small(dtype_for(name, rng), short, rng), n=n, norm=norm)
        if n % 3 == 0:
            long = points + int(rng.integers(1, 9))
            call(g, name, small(dtype_for(name, rng), long, rng), n=n, norm=norm)
            # Several at once, which NumPy does with vector instructions.
            count = int(rng.integers(2, 6))
            call(g, name, small(dtype_for(name, rng), (count, points), rng), n=n, norm=norm)
# Few of the results of long transforms.
for n in (200, 243, 251, 256, 509, 1000, 1009, 1024, 2310, 4096, 4097, 5003, 10007, 65536, 65537):
    for name in ONE:
        points = n // 2 + 1 if name in REAL_OUTPUT else n
        seed = small(np.dtype("f8") if n % 2 else np.dtype("f4"), 24, rng)
        step = points // 24 + 1
        for norm in NORMS[1:]:
            g.case(
                f"{name} of a long array",
                lambda seed, points, n, step, norm: getattr(np.fft, name)(
                    np.resize(seed, points) * (np.arange(points) % 101).astype(seed.dtype), n, norm=norm
                )[::step],
                seed, points, n, step, norm,
            )
g.save()

# --- types, norms, layouts, errors ----------------------------------------------------------

g = Golden("fft", "fft_api", duplicates="skip")
rng = g.rng
for name in ONE:
    for dtype in NUMBERS + LONGDOUBLES:
        # The results of longdouble transforms have more digits than a float64.
        a = np.array([[1, 0, 2, 1], [3, 1, 0, 1]], dtype) if dtype.char in "gG" else small(dtype, (2, 4), rng)
        for norm in NORMS:
            call(g, name, a, 4 if dtype.char in "gG" else None, norm=norm if dtype.char not in "gG" else None)
        call(g, name, a, axis=0, n=2)
    for dtype in (np.dtype(c) for c in ("f8", "f4", "e", "i4", ">f8", ">i2")):
        for a in layouts(small(dtype, (3, 5), rng)):
            for axis in (0, 1):
                call(g, name, a, axis=axis, norm=NORMS[rng.integers(4)])
    if name not in REAL_INPUT:
        for dtype in COMPLEX:
            for a in layouts(small(dtype, (4, 3), rng)):
                for axis in (0, 1):
                    call(g, name, a, axis=axis, norm=NORMS[rng.integers(4)])
    # Values that are not finite, and overflow.
    for dtype in [np.dtype(c) for c in ("efd" if name in REAL_INPUT else "efdFD")]:
        for value in (np.nan, np.inf, -np.inf, np.finfo(dtype).max, np.finfo(dtype).smallest_subnormal):
            for n in (1, 2, 5, 8):
                a = np.ones(8, dtype)
                a[rng.integers(8)] = value
                call(g, name, a, n=n, norm=NORMS[rng.integers(4)])
    # float16 has no room for these factors.
    for n in (300, 70000):
        for norm in NORMS:
            g.case(f"{name} sizes", lambda a, n, norm: getattr(np.fft, name)(a, n, norm=norm)[: 3], np.ones(3, "e"), n, norm)

    x = np.arange(12.0).reshape(3, 4)
    for n in (DEFAULT, None, 3, 1, 0, -1, -5):
        for axis in (DEFAULT, 0, 1, 2, 5, -2, -3, None, (0,), (0, 1), ()):
            call(g, name, x, n=n, axis=axis)
            call(g, name, x, n=n, axis=axis, norm="forward")
    for n in (2**62, 2**63 - 1, 2**61):
        call(g, name, x, n=n)
    for shape in ((), (0,), (1,), (2,), (3, 0), (0, 3), (3, 1), (1, 3), (0, 0), (2, 0, 3), (1, 1, 1)):
        for n in (DEFAULT, 1, 4, 5):
            for axis in (DEFAULT, 0, 1):
                # NumPy reads the first point of a spectrum without any.
                if name in REAL_OUTPUT and n is not DEFAULT and len(shape) > max(0, axis_of(axis)) and shape[axis_of(axis)] == 0:
                    continue
                call(g, name, np.ones(shape), n=n, axis=axis)
    for norm in ("", "bad", "Ortho", "ortho ", "None", "\u00e9'"):
        call(g, name, x, norm=norm)
    for dtype in (*DATETIMES[:2], *TIMEDELTAS[:2], *STRINGS, np.dtype("V6"), STRUCTURED[0], VSTRINGS[0]):
        call(g, name, np.zeros(4, dtype))
        call(g, name, np.zeros(4, dtype), norm="ortho")
        call(g, name, np.zeros(4, dtype), n=0)
    if name in REAL_INPUT:
        for dtype in COMPLEX:
            for norm in NORMS:
                call(g, name, np.ones(4, dtype), norm=norm)
        call(g, name, np.ones(4, "F"), out=np.zeros(3, "F"), mutates="out")

    # out=
    for out in (
        np.zeros((3, 4), "D"), np.zeros((3, 4), "F"), np.zeros((3, 3), "D"), np.zeros((3, 6)), np.zeros((3, 6), "f"),
        np.zeros((3, 6), "D"), np.zeros((3, 4)), np.zeros((3, 3)), np.zeros((3, 4), "l"), np.zeros((3, 6), "l"),
        np.zeros((3, 3), "l"), np.zeros((1, 4), "D"), np.zeros((1, 3), "D"), np.zeros((1, 6)), np.zeros((5, 4), "D"),
        np.zeros((5, 3), "D"), np.zeros((5, 6)), np.zeros(4, "D"), np.zeros(3, "D"), np.zeros(6), np.zeros((2, 3, 4), "D"),
        np.zeros((), "D"), np.zeros((3, 4), ">c16"), np.zeros((3, 3), ">c8"), np.zeros((3, 6), ">f4"), np.zeros((3, 6), "e"),
        np.zeros((3, 4), "S3"), np.zeros((3, 6), "?"),
    ):  # fmt: skip
        call(g, name, x, out=out, mutates="out")
        call(g, name, x.astype("f"), out=out.copy(), norm="ortho", mutates="out")
    readonly = np.zeros((3, 6 if name in REAL_OUTPUT else 3 if name in REAL_INPUT else 4), "d" if name in REAL_OUTPUT else "D")
    readonly.flags.writeable = False
    call(g, name, x, out=readonly)
    readonly = np.asfortranarray(np.zeros_like(readonly))
    for out in layouts(readonly, skip=("C", "readonly", "broadcast")):
        call(g, name, x, out=out, mutates="out")
        call(g, name, np.asfortranarray(x), out=out, norm="forward", mutates="out")


def in_place(name, make, **kwargs):
    """`make` returns operand and output, which overlap."""
    a, out = make()
    call(g, name, a, out=out, mutates=(0, "out"), **kwargs)


for name in ("fft", "ifft"):
    for dtype in COMPLEX:
        for axis in (0, 1):
            for order in "CF":
                y = small(dtype, (6, 6), rng).copy(order)
                along = lambda s: (s, slice(None)) if axis == 0 else (slice(None), s)
                for a, out in (
                    (slice(None), slice(None)), (slice(None), slice(4)), (slice(2, None), slice(1, 5)), (slice(3), slice(5)),
                    (slice(None), slice(None, None, -1)), (slice(None, None, 2), slice(1, 4)), (slice(1), slice(1)),
                ):  # fmt: skip
                    def make():
                        z = y.copy("K")
                        return z[along(a)], z[along(out)]

                    n = make()[1].shape[axis]
                    in_place(name, make, n=n, axis=axis)
                    in_place(name, make, n=n, axis=axis, norm="ortho")

                def transposed():
                    z = y.copy("K")
                    return z, z.T

                in_place(name, transposed, axis=axis)
    # The output repeats elements.
    z = np.zeros(4, "D")
    call(g, name, np.arange(12.0).reshape(3, 4) * 0 + np.arange(4.0), out=np.lib.stride_tricks.as_strided(z, (3, 4), (0, 16)), mutates="out")
for name, real, spectrum in (("rfft", 0, 1), ("ihfft", 0, 1), ("irfft", 1, 0), ("hfft", 1, 0)):
    for points in (8, 9):
        for count in (1, 3):

            def views():
                z = small(np.dtype("d"), (count, 12), rng)
                parts = z[:, :points], z[:, : points // 2 * 2 + 2].view("D")
                return parts if spectrum == 1 else parts[::-1]

            in_place(name, views, n=points)
g.save()

# --- several axes ---------------------------------------------------------------------------

g = Golden("fft", "fft_axes", duplicates="skip")
rng = g.rng
x = np.arange(12.0).reshape(3, 4)
cube = small(np.dtype("f4"), (2, 3, 4), rng)
for name in MANY + TWO:
    for a in (x, cube, np.arange(4.0), np.array(2.0), np.zeros((0, 2))):
        call(g, name, a)
        for axes in (None, (), (0,), (1,), (-1,), (0, 1), (1, 0), (-1, 0), (0, 0), (0, 0, 1), (1, 1, 0), (2,), (-3, 1), (0, 5), (5, 0), 0, 1, 5, [0, 1], [0]):
            for s in (DEFAULT, None, (), (2,), (3, 5), (5, 2), (-1, 3), (3, -1), (-1, -1), (-1,), (None, 3), (3, None), (None,), (None, -1), (0, 2), (2, 0), (-2, 2), (2, 3, 4), (4, 1, 3), [3, 4]):
                if a is not x and s not in (DEFAULT, None, (3, 5), (-1,), (None,), (4, 1, 3)):
                    continue
                if name in REAL_OUTPUT and 0 in a.shape and s is not DEFAULT:
                    continue
                call(g, name, a, s=s, axes=axes, norm=NORMS[rng.integers(4)] if a is x else DEFAULT)
        if a.ndim > 1 and name not in TWO:
            call(g, name, a, s=(-1, 3))
    for norm in ("bad", ""):
        call(g, name, x, norm=norm)
    # Shapes that differ between the transforms.
    for shape in ((3, 4), (3, 3), (3, 6), (2, 2), (4, 4), (3, 4, 1)):
        for char in "DdF":
            for s in (DEFAULT, (3, 4), (3, 2), (2, 2), (4, 4), (-1, 6)):
                call(g, name, x, s=s, axes=(0, 1), out=np.zeros(shape, char), mutates="out")
    for dtype in ("S3", "M8[s]"):
        call(g, name, np.zeros((2, 2), dtype))
        call(g, name, np.zeros((2, 2), dtype), axes=())
    call(g, name, np.ones((2, 2), "D"))

for i in range(1000):
    name = str(rng.choice(MANY + TWO + ONE))
    ndim = int(rng.integers(1, 5))
    shape = [int(n) for n in rng.integers(1, 6, ndim)]
    dtype = dtype_for(name, rng)
    a = list(layouts(small(dtype, shape, rng)))
    a = a[rng.integers(len(a))]
    norm = NORMS[rng.integers(4)]
    kwargs = {"norm": norm} if norm or rng.random() < 0.5 else {}
    if name in ONE:
        axis = kwargs["axis"] = int(rng.integers(-ndim, ndim))
        if rng.random() < 0.6:
            kwargs["n"] = int(rng.integers(1, 9))
    else:
        axes = kwargs["axes"] = [int(k) for k in rng.integers(-ndim, ndim, rng.integers(1, 4))]
        if rng.random() < 0.5:
            kwargs["s"] = tuple(int(n) for n in rng.integers(1, 7, len(axes)))
    if name in REAL_OUTPUT and rng.random() < 0.7:
        kwargs["n" if name in ONE else "s"] = 5 if name in ONE else (4,) * len(axes)
    mutates = ()
    if rng.random() < 0.5:
        with np.errstate(all="ignore"):
            try:
                like = getattr(np.fft, name)(a, **kwargs)
            except (ValueError, TypeError):
                like = np.zeros(shape, "D")
        real = like.dtype.kind == "f"
        out = list(layouts(like.astype(str(rng.choice(["d", "f", ">f4", "D"] if real else ["D", "F", ">c16"]))) * 0, skip=("readonly", "broadcast")))
        kwargs["out"] = out[rng.integers(len(out))]
        mutates = "out"
    call(g, name, a, mutates=mutates, **kwargs)
g.save()

# --- the ufuncs -----------------------------------------------------------------------------

g = Golden("fft", "fft_gufuncs", duplicates="skip")
rng = g.rng
UFUNCS = [umath.fft, umath.ifft, umath.rfft_n_even, umath.rfft_n_odd, umath.irfft]


def ufunc(f, *args, **kwargs):
    if kwargs.get("out") is not None:
        kwargs["mutates"] = "out"
    return g.case(f"ufunc {f.__name__}", f, *args, **kwargs)


for f in UFUNCS:
    g.case(f"describe {f.__name__}", lambda: (f.nin, f.nout, f.signature, f.types, f.identity))
    real_in, real_out = f.__name__.startswith("r"), f.__name__ == "irfft"
    result = "d" if real_out else "D"
    for char in "?bHlefd" if real_in else "?bHlefdFD":
        a = np.ones((2, 3), char)
        for factor in (1, 2, 0.5, 1j, 2**70, np.float32(0.3), np.float64(0.3), np.float16(0.3), np.int8(2), np.True_, np.complex64(2)):
            for out in ("d", "f") if real_out else ("D", "F"):
                ufunc(f, a, factor, out=np.zeros((2, 4), out))
    a, b = np.arange(6.0).reshape(2, 3), np.zeros((2, 4), result)
    ufunc(f, a, 1)
    ufunc(f, a, 1, out=None)
    ufunc(f, 1.0, 1, out=b)
    ufunc(f, a, 1, out=np.zeros((), result))
    ufunc(f, np.zeros((0, 3)), 1, out=np.zeros((0, 4), result))
    ufunc(f, a, np.array([1.0, 2.0]), out=b)
    ufunc(f, a, np.array([1.0, 2.0, 3.0]), out=b)
    ufunc(f, a, np.array([[1.0], [2.0], [3.0]]), out=np.zeros((3, 2, 4), result))
    ufunc(f, a[0], np.arange(5.0), out=np.zeros((5, 4), result))
    ufunc(f, a[0], np.arange(5.0, dtype="f"), out=np.zeros((5, 4), result.lower() if real_out else "F"))
    ufunc(f, a[:, :0], 1, out=np.zeros((2, 0), result)) if f.__name__.endswith("fft") and not real_out else None  # rfft crashes
    # NumPy's vectorised branch does nothing for empty transforms. For rfft_n_even, whose output is
    # not empty then, the port always raises the error of the other branch.
    for count in (1,) if f is umath.rfft_n_even else (1, 2, 3, 4, 5):
        for char in result, result.replace("d", "f").replace("D", "F"):
            size = 1 if real_in else 0
            ufunc(f, np.ones((count, 3), "d" if real_in else "D"), 1, out=np.zeros((count, size), char))
            ufunc(f, np.ones((count, 3), "f" if real_in else "F"), np.float32(2), out=np.zeros((count, size), char))
            ufunc(f, np.ones((count, 3), "f" if real_in else "F"), np.ones(count, "f"), out=np.zeros((count, size), char))
    for order in "CFAK":
        ufunc(f, np.asfortranarray(a), 1, out=b, order=order)
    for casting in ("no", "equiv", "safe", "same_kind", "unsafe"):
        for char in "lfdFD":
            for out in "lfdFD":
                ufunc(f, a.astype(char), 1, out=np.zeros((2, 4), out), casting=casting)
    for dtype in ("d", "f", "D", "F", "l"):
        ufunc(f, a, 1, out=b, dtype=np.dtype(dtype))
        ufunc(f, a, 1, out=b, dtype=np.dtype(dtype), casting="unsafe")
    for axes in (
        [0, (), 1], [1, (), 1], [(0,), (), (0,)], [-1, (), -1], [0, (), 0], [2, (), 1], [1, (), 5], [1, 0, 1], [1, ()], [1, 1], [(0, 1), (), 1], [1, None, 1], [None, (), 1],
    ):  # fmt: skip
        ufunc(f, a, 1, out=b, axes=axes)
        ufunc(f, a, 1, out=np.zeros((4, 3), result), axes=axes)
    ufunc(f, a, 1, out=b, axis=1)
    ufunc(f, a, 1, out=b, keepdims=True)
    ufunc(f, a, 1, out=b, keepdims=False)
    ufunc(f, a.astype("S3"), 1, out=b)
    # The output is the input, but transformed along another axis. NumPy raises "stride mismatch"
    # or destroys the input while it reads it: the results of separate memory are right.
    if f.__name__ in ("fft", "ifft"):
        for char in "FD":
            for n in (1, 2, 3, 7):
                for axes in ([0, (), 1], [1, (), 0], [0, (), 0], [1, (), 1]):
                    a = small(np.dtype(char), (n, n), rng)
                    g.case(f"in place {f.__name__}", lambda a, axes: f(a, 1, axes=axes, out=np.zeros_like(a)), a, axes=axes)
g.save()
