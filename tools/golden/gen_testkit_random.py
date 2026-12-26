"""Randomised cases for the tests of the golden harness (crates/testkit/tests/selftest_random.rs):
views of random dtypes and layouts, nested lists, indices, objects and dtype strings."""

from golden import *  # noqa: F403  (must come before numpy)
import numpy as np

g = Golden("testkit", "selftest_random", duplicates="skip")
rng = g.rng

T = np.dtypes.StringDType
SCALARS = "?bBhHiIlLqQefdFD" + "SUVMm"
UNITS = "Y M W D h m s ms us ns ps fs as".split()


def pick(items):
    return items[int(rng.integers(len(items)))]


def random_scalar_dtype(objects=False):
    c = pick(SCALARS + "OO" if objects else SCALARS)
    if c in "SUV":
        c += str(rng.integers(1, 6))
    elif c in "mM":
        c = f"{c}8[{rng.integers(1, 30)}{pick(UNITS)}]"
    return np.dtype(pick("<>") + c)


def random_dtype(depth=2, objects=False):
    if depth == 0 or rng.random() < 0.5:
        return random_scalar_dtype(objects)
    fields = []
    for i in range(rng.integers(1, 4)):
        base = random_dtype(depth - 1, objects)
        shape = tuple(map(int, rng.integers(1, 3, rng.integers(0, 3))))
        name = pick(["a", "\u00e9", "x y", ""]) + str(i)
        fields.append(((f"t{i}", name) if rng.random() < 0.2 else name, base, shape))
    dt = np.dtype(fields, align=bool(rng.integers(2)))
    if rng.random() < 0.4 and not objects:
        # Gaps, and fields that are not in the order of their offsets.
        gap = int(rng.integers(0, 4))
        names, offsets, at = list(dt.names), {}, gap
        for i in rng.permutation(len(names)):
            offsets[names[i]] = at
            at += dt.fields[names[i]][0].itemsize + gap
        formats = [dt.fields[n][0] for n in names]
        offsets = [offsets[n] for n in names]
        dt = np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": at + 1})
    return dt


def random_bytes_array(dt, shape):
    """Any bit pattern, NaNs and invalid code points included."""
    size = int(np.prod(shape, dtype=int))
    raw = np.frombuffer(bytearray(rng.bytes(size * dt.itemsize)), np.uint8)
    if rng.random() < 0.3:
        raw = np.concatenate([np.zeros(1, np.uint8), raw])[1:]
    a = np.ndarray(shape, dt, buffer=raw.data, order=pick("CF")) if size else np.empty(shape, dt)
    return a if rng.random() < 0.7 else a.copy()


def random_view(a):
    """Slices with any step, transposed, broadcast, with new and dropped axes."""
    index = []
    for n in a.shape:
        k = rng.random()
        if k < 0.1 and n:
            index.append(int(rng.integers(-n, n)))
            continue
        bounds = [None if rng.random() < 0.4 else int(rng.integers(-n - 1, n + 2)) for _ in "ab"]
        index.append(slice(*bounds, pick([None, 1, 2, 3, -1, -2, 10**9])))
        if k > 0.9:
            index.append(None)
    out = a[(*index, ...)]
    out = out.transpose(rng.permutation(out.ndim))
    if rng.random() < 0.15:
        out = np.broadcast_to(out, (2, *out.shape))
    if out.dtype.names and rng.random() < 0.3:
        out = out[pick(out.dtype.names)]
    if rng.random() < 0.1:
        out = out.view()
        out.flags.writeable = False
    return out


def random_shape():
    return tuple(map(int, rng.choice([0, 1, 2, 3, 4, 7], rng.integers(0, 4), p=P)))


P = [0.05, 0.15, 0.3, 0.25, 0.15, 0.1]


def identity(x):
    return x


def clear(a, b):
    """Two views of one array: writes to one of them are seen through the other."""
    b[...] = np.zeros((), b.dtype)
    return a.copy()


for _ in range(N_VIEWS := 260):
    a = random_bytes_array(random_dtype(), random_shape())
    g.case("identity", identity, random_view(a))
    x, y = random_view(a), random_view(a)
    if y.flags.writeable:
        g.case("clear", clear, x, y, mutates=1)


# Objects of all kinds, nested.
TEXT = ["", "a", "'", '"', "'\"", "\\", "\\u0041", "\n\r\t\0\x1f\x7f"]
TEXT += ["\x80\xa0\xa1\xad\xff", "\u200b", "\U000e0001", "\U0001f600", "\u4e2d", "\u0378", "\\\u200b"]


def random_object(depth=2):
    k = rng.integers(9 if depth else 7)
    if k == 0:
        return pick([None, True, False])
    if k == 1:
        return int(rng.integers(-5, 5)) * int(rng.integers(0, 2**62)) ** int(rng.integers(0, 4))
    if k in (2, 3):
        edges = [0.0, -0.0, 1e16, 9999999999999998.0, 1e-4, 9.9e-5, 5e-324, np.inf, -np.inf]
        edges.append(np.nan)
        number = rng.normal(size=2) * 10.0 ** rng.integers(-30, 30, 2)
        parts = [float(pick(edges) if rng.random() < 0.5 else x) for x in number]
        return parts[0] if k == 2 else complex(*parts)
    if k in (4, 5):
        return "".join(pick(TEXT) for _ in range(rng.integers(0, 4)))
    if k == 6:
        return pick([rng.bytes(int(rng.integers(0, 9))), b"'", b"'\"", b"\\\n"])
    items = [random_object(depth - 1) for _ in range(rng.integers(0, 3))]
    return items if k == 7 else tuple(items)


def fill(a):
    if a.dtype.names is None and a.dtype.subdtype is None:
        if a.dtype == object:
            for i in np.ndindex(a.shape):
                a[i] = random_object()
        return a
    for name in a.dtype.names:
        fill(a[name])
    return a


for _ in range(N_OBJECTS := 60):
    a = fill(np.zeros(random_shape(), pick([object, random_dtype(2, objects=True)]), pick("CF")))
    g.case("identity", identity, random_view(a))
    if a.size:
        g.case("first", lambda a: a[(0,) * a.ndim], a if a.dtype == object else np.array(1, object))
# Halfway between two shortest decimals, and powers of two next to them.
halfway = [1698471683198711.25, 1773833960236488.25, 2.0**-24, 2.0**-1018, 2.0**89, 2.0**53, 1e23]
g.case("identity", identity, np.array(halfway, object))
for dt in [T(), T(na_object=np.nan), T(na_object=None), T(na_object="NA")]:
    for text in [*TEXT, "x" * 300]:
        g.case("first", lambda a: a[0], np.array([text, "other"], dt))
    if hasattr(dt, "na_object"):
        g.case("first", lambda a: a[0], np.array([dt.na_object, "other"], dt))


# What NumPy makes of nested lists.
def random_nested(shape, kinds):
    if shape:
        return pick([list, tuple])(random_nested(shape[1:], kinds) for _ in range(shape[0]))
    small = int(rng.integers(-3, 4))
    values = {"b": small > 0, "i": small, "u": 2**63 + abs(small), "I": -(2**63), "f": small / 2}
    values |= {"c": complex(small, 1), "o": 2**64 + small}
    return values[pick(kinds)]


for _ in range(N_LISTS := 260):
    kinds = "".join(rng.choice(list("biuIfco"), rng.integers(1, 4), p=[0.16] * 6 + [0.04]))
    x = random_nested(random_shape(), kinds)
    if rng.random() < 0.1 and isinstance(x, list):
        x.append(pick([1, [1], []]))
    try:
        dtype = np.asarray(x).dtype
    except (ValueError, OverflowError):
        dtype = np.dtype(object)
    # The port's helper refuses what does not become an array of numbers.
    g.case("asarray" if dtype != object else "not_numbers", *(
        (np.asarray, x) if dtype != object else (lambda x: None, x)
    ))
for x in ("", "a\0", b"", b"\0", True, 5, 2**63, 1.5, 1j):
    g.case("asarray", np.asarray, x)

# Indices.
for _ in range(N_INDEX := 200):
    a = np.arange(60, dtype="i2").reshape(3, 4, 5)
    index = []
    for n in a.shape[: rng.integers(0, 4)]:
        if rng.random() < 0.3:
            index.append(int(rng.integers(-n, n)))
        else:
            far = [None, 0, -1, 2, 2**63 - 1, -(2**63), 10**30, -(10**30)]
            index.append(slice(pick(far), pick(far), pick([None, 1, -1, 2, 10**30, -(10**30)])))
    for item in (None, ...):
        if rng.random() < 0.3:
            index.insert(int(rng.integers(len(index) + 1)), item)
    g.case("index", lambda a, i: a[i], a, tuple(index))
g.case("index_array", lambda i: np.asarray(i[0]), ((True, False, True),))
for item in ([[]], [], (0, 1), [[1], [0]], [2.5], ["f"], [True, True, False]):
    g.case("index_array", lambda i: np.asarray(i, np.intp if np.size(i) == 0 else None), item)

# Dtypes given as text. longdouble has another size in the port.
NAMES = """
    b B h H i I l L q Q p P n N e f d F D ? O S U V M m T a g G b1 i1 i2 i4 i8 u1 u2 u4 u8 f2
    f4 f8 c8 c16 B1 S5 a5 U3 V2 O8 M8 m8 M8[ns] m8[25s] M8[] M8[2] int int_ intp uint uintp
    float double complex single half bool str bytes object void int0 bool_ str_ bytes_ object_
    int8 int16 int32 int64 uint8 uint16 uint32 uint64 float16 float32 float64 longdouble
    complex64 complex128 clongdouble csingle cdouble byte ubyte short ushort intc uintc long
    ulong longlong ulonglong datetime64 timedelta64 datetime64[ns] timedelta64[25s] StringDType
    unicode i3 f3 h2 d8 l8 m8[generic] D16 e2 string float_ O4 M4 T16 v2 >f8 <f8 =f8 |f8 >b |S3
    >U3 >M8[ms] >m8 >S2 >T <O >? >V3 >int >float64 <int16 =bool |int8 >datetime64[s] user
    cfloat
""".split()
for name in NAMES:
    try:
        np.dtype(name)
        g.case("dtype", np.dtype, name)
    except TypeError:
        g.case("no_dtype", lambda name: None, name)

# Python integers as float.
halfway = 2**64 + 2**11
for v in (2**53 + 1, halfway, halfway + 1, 2**1024 - 2**970 - 1, -(10**300), 10**22, 10**23):
    g.case("float", float, v)
g.case("no_float", lambda v: None, 2**1024 - 2**970)

if __name__ == "__main__":
    g.save()
