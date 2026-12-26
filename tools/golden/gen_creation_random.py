"""Random calls of np.array and relatives, and random assignments and copies.

GOLDEN_SCALE=<n> records n times as many cases, for a single thorough run.
"""

import os

import golden
from golden import *  # must come before numpy
import numpy as np

SCALE = int(os.environ.get("GOLDEN_SCALE", "1"))
DTYPES = [np.dtype(c) for c in "?bBhHiIlLqQefdFD"]
DTYPES += [np.dtype(c) for c in (">i2", ">u4", ">f2", ">f8", ">c8", "S2", "S5", "U1", "U6", ">U3")]
DTYPES += [np.dtype(c) for c in ("M8[s]", "M8[D]", "m8[ms]", ">m8[h]", "V3", "O", "i2,f8", "u1,(2,)i4")]
DTYPES += [StringDType()]
OPEN = [np.dtype(c) for c in ("S", "U", "V", "M8", "m8")]


class Cases(Golden):
    def case(self, *args, **kwargs):
        try:
            super().case(*args, **kwargs)
        except golden.Unencodable:
            pass  # layouts of objects, mostly


class Random:
    def __init__(self, rng):
        self.rng = rng

    def chance(self, p):
        return self.rng.random() < p

    def pick(self, items):
        return items[int(self.rng.integers(len(items)))]

    def dtype(self, open_too=False):
        return self.pick(DTYPES + OPEN if open_too else DTYPES)

    def shape(self, max_ndim=4):
        n = int(self.rng.integers(0, max_ndim + 1))
        return tuple(self.rng.choice([0, 1, 1, 2, 3, 4], n, p=[0.04, 0.2, 0.2, 0.26, 0.2, 0.1]).tolist())

    # Python objects.

    def int(self):
        if self.chance(0.5):
            return int(self.rng.integers(-3, 120))
        edge = 2 ** self.pick([7, 8, 11, 15, 16, 24, 31, 32, 53, 63, 64, 70, 128, 1024])
        return self.pick([-1, 1]) * edge + int(self.rng.integers(-2, 3))

    def float(self):
        if self.chance(0.5):
            return float(self.rng.integers(-40, 900)) / 8
        if self.chance(0.3):
            return self.pick([0.0, -0.0, np.nan, np.inf, -np.inf, 65519.999, 65520.0, 3.4028235677973366e38, 5e-324])
        if self.chance(0.3):
            # Just beside the middle of two half or single precision numbers.
            digits = self.pick([10, 23])
            middle = 1 + (2 * int(self.rng.integers(2**digits)) + 1) * 2.0 ** -(digits + 1)
            middle += self.pick([-1, 0, 1]) * 2.0 ** -self.pick([30, 40, 52])
            return middle * 2.0 ** int(self.rng.integers(-27, 15))
        return float(self.rng.normal()) * 10.0 ** int(self.rng.integers(-50, 50))

    def text(self):
        if self.chance(0.4):
            return str(self.pick([self.int(), self.float()]))[:30]
        return "".join(self.pick(list("ab1 9.\0\u00e9\u4e2d\U0001f600")) for _ in range(self.rng.integers(0, 5)))

    def scalar(self):
        kind = int(self.rng.integers(12))
        if kind < 4:
            return self.int()
        if kind < 7:
            return self.float()
        if kind == 7:
            return complex(self.float(), self.float())
        if kind == 8:
            return self.chance(0.5)
        if kind == 9:
            return self.text()
        if kind == 10:
            return self.text().encode("latin1", "replace")
        return self.array((), self.pick(DTYPES[:16]))[()]

    def nested(self, shape, kind):
        if not shape:
            return kind()
        if len(shape) == 1 and self.chance(0.07):
            return self.array(shape)
        rows = [self.nested(shape[1:], kind) for _ in range(shape[0])]
        if rows and self.chance(0.03):
            rows[self.rng.integers(len(rows))] = self.pick([[], [1], 1, rows[:], np.zeros(2, "i1")])
        return tuple(rows) if self.chance(0.1) else rows

    def value(self, max_ndim=3):
        # Mostly lists of one type.
        kinds = [self.int, self.float, self.scalar, self.text, lambda: self.chance(0.5)]
        kinds += [lambda: int(self.rng.integers(100)), lambda: (self.int(), self.float())]
        return self.nested(self.shape(max_ndim), self.pick(kinds))

    # Arrays.

    def numbers(self, n, dtype):
        """Values that all dtypes can hold."""
        v = self.rng.integers(0, 100, n)
        if dtype.names:
            out = np.zeros(n, dtype)
            for name in dtype.names:
                out[name] = v.reshape(-1, *(1,) * len(dtype[name].shape))
            return out
        if dtype.kind == "V":
            return np.array([bytes([i, 1, i]) for i in v], dtype)
        if dtype.kind in "SUTO":
            return np.array(v.tolist(), object).astype(dtype)
        return v.astype(dtype)

    def array(self, shape=None, dtype=None):
        """An array with these elements and any memory layout."""
        shape = self.shape() if shape is None else shape
        dtype = self.dtype() if dtype is None else dtype
        if dtype.itemsize == 0 or dtype in OPEN:
            dtype = np.dtype("i4")
        steps = [self.pick([1, 1, 1, -1, 2, -2, 3]) for _ in shape]
        if self.chance(0.4) or dtype.hasobject:
            steps = [1] * len(shape)
        whole = [n * abs(s) for n, s in zip(shape, steps)]
        axes = self.rng.permutation(len(shape)) if self.chance(0.5) else np.arange(len(shape))
        size = int(np.prod(whole))
        data = self.numbers(size, dtype)
        if self.chance(0.1) and not dtype.hasobject and size:
            raw = np.zeros(data.nbytes + 1, "u1")
            raw[1:] = np.frombuffer(data.tobytes(), "u1")
            data = np.frombuffer(raw.data, dtype, offset=1)
        a = data.reshape([whole[i] for i in axes]).transpose(np.argsort(axes))
        a = a[(..., *(slice(None, None, s) for s in steps))]
        if a.ndim and self.chance(0.05) and a.shape[0]:
            a = np.broadcast_to(a[:1], a.shape)
        return a if a.shape == tuple(shape) else a.reshape(shape)

    def index(self, shape):
        def one(n):
            if self.chance(0.25):
                return int(self.rng.integers(-n, n)) if n and self.chance(0.98) else n
            ends = [None, None, *range(-n - 1, n + 2)]
            return slice(self.pick(ends), self.pick(ends), self.pick([None, 1, -1, 2, -2, 3, n + 1]))

        used = int(self.rng.integers(0, len(shape) + 1))
        front = int(self.rng.integers(0, used + 1)) if self.chance(0.4) else used
        out = [one(n) for n in shape[:front]]
        if front < used or self.chance(0.1):
            out += [Ellipsis, *(one(n) for n in shape[len(shape) - used + front :])]
        if self.chance(0.2):
            out.insert(int(self.rng.integers(len(out) + 1)), None)
        return tuple(out)


# --- creation ------------------------------------------------------------------

g = Cases("core", "creation_random", duplicates="skip")
r = Random(g.rng)
for _ in range(420 * SCALE):
    kw = {"dtype": r.dtype(True)} if r.chance(0.8) else {}
    g.case("array", np.array, r.value(), **kw)
for _ in range(60 * SCALE):
    kw = {"dtype": r.dtype(True)} if r.chance(0.6) else {}
    kw |= {"order": r.pick("KACF"), "copy": r.pick([True, None, None, False]), "ndmin": int(r.rng.integers(6))}
    a = r.array()
    if a.dtype.char == "T":
        kw.pop("dtype", None)  # whether it is the same depends on the identity
    g.case("array", np.array, r.value() if r.chance(0.2) else a, **kw)
for _ in range(60 * SCALE):
    name = r.pick(["zeros_like", "ones_like", "full_like"])
    kw = {"order": r.pick("KACF")}
    if r.chance(0.5):
        kw["dtype"] = r.dtype(True)
    if r.chance(0.3):
        kw["shape"] = r.shape()
    extra = [r.scalar()] if name == "full_like" else []
    g.case(name, getattr(np, name), r.array(), *extra, **kw)
for _ in range(30 * SCALE):
    kw = {"dtype": r.dtype()} if r.chance(0.6) else {}
    g.case("full", np.full, r.shape(), r.scalar(), order=r.pick("CF"), **kw)


def arange_number():
    kind = int(r.rng.integers(8))
    if kind < 3:
        return int(r.rng.integers(-30, 30))
    if kind < 6:
        return float(r.rng.integers(-300, 300)) / r.pick([1, 4, 7, 10])
    if kind == 6:
        return complex(int(r.rng.integers(-9, 30)), int(r.rng.integers(-9, 30)))
    dtype = np.dtype(r.pick("bBhHilLefdFD"))  # differences of uint32 wrap to billions
    return dtype.type(int(r.rng.integers(0, 40)))


for _ in range(150 * SCALE):
    kw = {"dtype": np.dtype(r.pick("bBhHiIlLqQefdFDO"))} if r.chance(0.6) else {}
    g.case("arange", np.arange, arange_number(), arange_number(), arange_number(), **kw)
for _ in range(80 * SCALE):
    shape = list(r.shape())
    arrays = []
    axis = int(r.rng.integers(max(len(shape), 1)))
    dtypes = [r.dtype()] if r.chance(0.4) else [r.dtype(), r.dtype()]
    for _ in range(int(r.rng.integers(1, 5))):
        if shape:
            shape[axis] = int(r.rng.integers(4))
        arrays.append(r.array(shape, r.pick(dtypes)))
    kw = {"casting": "unsafe"} if r.chance(0.5) else {}
    if r.chance(0.3):
        # NumPy can crash when it converts text to times here.
        kw["dtype"] = r.pick([d for d in DTYPES + OPEN if d.kind not in "mM"])
    g.case("concatenate", np.concatenate, arrays, axis if shape and r.chance(0.8) else None, **kw)
    values = [r.scalar() if r.chance(0.5) else a for a in arrays]
    g.case("concatenate mixed", np.concatenate, values, None, **kw)
for _ in range(30 * SCALE):
    g.case("resize", np.resize, r.array(), r.shape(3))
    items = r.nested((int(r.rng.integers(5)),), r.pick([r.int, r.float, r.scalar, r.text]))
    items = list(items)
    dtype = r.dtype(True)
    if dtype.char != "T":  # NumPy can crash
        g.case("fromiter", lambda v, d, count: np.fromiter(iter(v), d, count), items, dtype, count=-1)
g.save()


# --- assignment ----------------------------------------------------------------

g = Cases("core", "assignment_random", duplicates="skip")
r = Random(g.rng)


def setitem(a, index, value):
    a[index] = value


for _ in range(300 * SCALE):
    a = r.array().copy(order="K")
    index = r.index(a.shape)
    try:
        part = np.shape(a[index])
    except IndexError:
        part = ()
    kind = int(r.rng.integers(5))
    if kind == 0:
        value = r.scalar()
    elif kind == 1:
        value = r.value()
    elif kind == 2:
        value = r.nested(part, r.pick([r.int, r.float, r.scalar, r.text]))
    else:
        part = [1 if r.chance(0.2) else n for n in part]
        value = r.array(part[int(r.rng.integers(len(part) + 1)) if r.chance(0.3) else 0 :])
        if a.dtype.char == "O" and value.ndim == 0:
            value = value[()]  # the array itself would become an element
    g.case("setitem", setitem, a, index, value, mutates=0)
for _ in range(150 * SCALE):
    # Views of the same memory. Where NumPy copies in an order that destroys the source,
    # this order is part of the result.
    a = r.numbers(48, np.dtype(r.pick(["u1", "i2", ">i4", "f8", "S3", "O"])))
    shape = r.pick([(48,), (6, 8), (2, 24), (4, 3, 4)])
    a = a.reshape(shape, order=r.pick("CF"))
    try:
        x, y = a[r.index(shape)], a[r.index(shape)]
    except IndexError:
        continue
    if not (isinstance(x, np.ndarray) and isinstance(y, np.ndarray)):
        continue
    if r.chance(0.4):
        y = y.T
    if r.chance(0.7):
        while y.ndim > x.ndim and y.shape[0]:
            y = y[0, ...]
        cut = tuple(slice(0, min(m, n)) for m, n in zip(x.shape[max(x.ndim - y.ndim, 0) :], y.shape))
        x, y = x[(..., *cut)], y[cut]
    kw = {}
    if r.chance(0.2):
        kw["where"] = r.rng.random(x.shape) < 0.6
    g.case("copyto", np.copyto, x, y, casting="unsafe", mutates=0, **kw)
for _ in range(100 * SCALE):
    a = r.array().copy(order="K")
    shape = [1 if r.chance(0.2) else n for n in a.shape]
    source = r.scalar() if r.chance(0.4) else r.array(shape[int(r.rng.integers(len(shape) + 1)) :])
    kw = {"where": r.rng.random(a.shape[-1:]) < 0.6} if r.chance(0.3) else {}
    if r.chance(0.7):
        kw["casting"] = r.pick(["unsafe", "unsafe", "safe", "equiv", "no"])
    g.case("copyto", np.copyto, a, source, mutates=0, **kw)
for _ in range(60 * SCALE):
    g.case("fill", lambda a, v: a.fill(v), r.array().copy(order="K"), r.value(1), mutates=0)
g.save()


g = Cases("core", "access_random", duplicates="skip")
r = Random(g.rng)
for _ in range(60 * SCALE):
    a = r.array()
    g.case("getitem", lambda a, index: a[index], a, r.index(a.shape))
    a, dtype = r.array(), r.dtype(True)
    # Without a copy, StringDType depends on the identity of the dtypes.
    copy = a.dtype.char == dtype.char == "T" or r.chance(0.6)
    g.case("astype", lambda a, dtype, **kw: a.astype(dtype, **kw), a, dtype, order=r.pick("CFAK"), copy=copy)
    g.case("copy", lambda a, order: a.copy(order), r.array(), r.pick("CFAK"))
    a = r.array()
    if not a.dtype.hasobject:  # addresses
        g.case("tobytes", lambda a, order: a.tobytes(order), a, r.pick("CFAK"))
    g.case("tolist", lambda a: a.tolist(), r.array(r.shape(2)))
g.save()
