"""Golden cases for fftshift, ifftshift, fftfreq and rfftfreq, and for transforms of objects."""

from golden import *  # must come before numpy
import numpy as np

g = Golden("fft", "fft_helper", duplicates="skip")
rng = g.rng


def call(name, *args, **kwargs):
    g.case(name, getattr(np.fft, name), *args, **kwargs)


for name in ("fftshift", "ifftshift"):
    # numpy/fft/tests/test_helper.py
    for a in (
        [0, 1, 2, 3, 4, -4, -3, -2, -1], [0, 1, 2, 3, 4, -5, -4, -3, -2, -1], [[0, 1, 2], [3, 4, -4], [-3, -2, -1]],
        [[0, 1], [2, 3], [4, 5]], [[0, 0, 1], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
    ):  # fmt: skip
        a = np.array(a)
        call(name, a)
        for axes in (None, 0, 1, -1, (0,), (0, 1), (1, 0), (0, 0), (0, -2), (), 5, -5, (0, 5), (5, 0), [1]):
            call(name, a, axes=axes)
    for shape in ((), (0,), (1,), (0, 3), (3, 0), (1, 1), (2, 3, 4), (5, 1, 2), (3, 2, 5, 2)):
        a = np.arange(int(np.prod(shape))).reshape(shape)
        for axes in (None, 0, -1, (0, -1), (0, 1, 2), ()):
            call(name, a, axes=axes)
    for dtype in ALL_DTYPES:
        if dtype.kind != "O":
            for a in layouts(sample(dtype, (3, 4), rng)):
                call(name, a)
                call(name, a, axes=1)

COUNTS = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 100, 101, 127, 128, 255, 256, 1000, 1001]
PLAIN = [1.0, 0.5, 3, 0.1, -2.5, 0, 0.0, -0.0, 1e308, 1e-320, float("inf"), float("nan"), True, 1e39, 1e5, 1j, 0.3 - 2j, 0j, 2**70, 10**400]
SCALARS = [c(v) for c in (np.float64, np.float32, np.float16, np.complex64, np.complex128, np.int8, np.uint8, np.int64, np.uint64, np.bool_) for v in (0, 1, 3)]
SCALARS += [np.float32(0.1), np.float16(0.3), np.float16(6e4), np.float32(1e38), np.float64(1e308), np.float64(1e-320), np.int64(2**62), np.uint64(2**63), np.int8(-128), np.float64("nan")]
ARRAYS = [np.array([1.0, 2.0]), np.array([0, 1, 2, 3]), np.array([[0.5], [2.0]]), np.array([1.0, 2, 4, 5], "f"), np.array([], "d"), np.array([100, 2, 3, 4], "b"), np.array([1j, 2, 0, 1])]
for name in ("fftfreq", "rfftfreq"):
    for n in COUNTS:
        call(name, n)
        call(name, n, 0.7)
        call(name, np.int64(n), np.pi)
        for char in "bBhHiIlLqQ":
            if n <= np.iinfo(char).max:
                call(name, np.dtype(char).type(n))
                call(name, np.dtype(char).type(n), 2)
    for n in (4, 5, 0):
        for d in PLAIN + SCALARS + ARRAYS:
            if d is True and n == 0:
                continue  # the port takes it for np.True_, which gives a warning instead of an error
            call(name, n, d)
            if n:
                call(name, np.int64(n), d)
                call(name, np.uint8(n), d)
                call(name, np.int8(n * 25), d)
    for n in (-1, -2, -3, -4, -100, -(2**62), 2**61, 2**62, 2**63 - 1, 2**63, 2**64, 2**70, -(2**70), 10**400, -(10**400)):
        if name == "rfftfreq" and n in (2**61, 2**64):
            continue  # NumPy tries to allocate 2**61 bytes, or takes 2.0**63 points for none
        call(name, n)
        call(name, n, 0)
        call(name, n, 1j)
        call(name, n, np.float32(2))
    for n in [np.dtype(c).type(np.iinfo(c).min) for c in "bhil"] + [np.int8(-3), np.int16(-1), np.uint64(2**63), np.uint64(2**63 - 1)]:
        call(name, n)
        call(name, n, np.int8(2))
    for n in (4.0, 4.5, 1j, np.float64(4), np.complex64(4), np.array([4]), np.array([4.0, 2]), np.bool_(True), np.str_("4")):
        call(name, n)
        call(name, n, 0)
g.save()

# Elements that are Python objects have no transform, but `out` may take them.
g = Golden("fft", "fft_objects")
for name in ("fft", "ifft", "rfft", "irfft", "hfft", "ihfft"):
    for norm in ("backward", "ortho", "forward"):
        a = np.array([1, 2.5, 3], object)
        call(name, a, norm=norm)
        call(name, np.array([], object), norm=norm)
        points = {"rfft": 2, "ihfft": 2, "irfft": 4, "hfft": 4}.get(name, 3)
        call(name, np.arange(3.0), norm=norm, out=np.zeros(points, object), mutates="out")
for name in ("fftn", "ifftn", "rfftn", "irfftn"):
    call(name, np.arange(6.0).reshape(2, 3), out=np.zeros((2, 2 if name == "rfftn" else 3), object), mutates="out")
    call(name, np.arange(6.0).reshape(2, 3).astype(object))
for name in ("fftshift", "ifftshift"):
    call(name, np.array([1, "a", None, 2.5, (1, 2)], object))
for n in (4, np.int64(4)):
    call("fftfreq", n, np.array([1, 2.5, 3, 4], object))
g.save()

g = Golden("fft", "fft_times")
for name in ("fftfreq", "rfftfreq"):
    call(name, np.timedelta64(4, "s"))
    call(name, 4, np.timedelta64(4, "s"))
g.save()
