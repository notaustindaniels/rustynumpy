"""Golden records for the sorting kernels (crates/math/src/sorting).

The arrays are not stored: this file and crates/math/tests/k_sort/data.rs build the
same ones from a recipe, and the records hold hashes of what NumPy does with them.
A hash of the inputs shows if the two recipes ever differ.
"""

import ctypes
import functools

import golden
import numpy as np

CRATE = "math"
U64 = np.uint64
GOLDEN = U64(0x9E3779B97F4A7C15)


# --- recipe: keep in step with data.rs ----------------------------------------


def mix(x):
    x = np.asarray(x, dtype=U64)
    x = (x ^ (x >> U64(30))) * U64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> U64(27))) * U64(0x94D049BB133111EB)
    return x ^ (x >> U64(31))


def noise(n, seed):
    return mix(np.arange(1, n + 1, dtype=U64) * GOLDEN + U64(seed))


def combine(h, value):
    return (int(h) * 0x100000001B3 + int(value) + 1) % 2**64


def digest(a):
    """Order-dependent hash of the memory of an array."""
    data = np.ascontiguousarray(a).tobytes()
    data += b"\0" * (-len(data) % 8)
    words = np.frombuffer(data, dtype="<u8")
    return int(mix(words + np.arange(1, words.size + 1, dtype=U64) * GOLDEN).sum(dtype=U64))


def killer(n):
    """Drives quicksort with a median of three pivot into its depth limit."""
    d = np.arange(n, dtype=np.int64)
    x = d
    while x.size > 3:
        mid = x.size // 2
        x[mid], x[-2] = x[-2], x[mid]
        x = x[:-2]
    return d


def ranks(pattern, n, seed):
    i = np.arange(n, dtype=np.int64)
    r = noise(n, seed)
    match pattern:
        case "random" | "special":
            return r.astype(np.int64)
        case "sorted":
            return i
        case "reversed":
            return n - i
        case "constant":
            return i * 0 + 7
        case "few":
            return (r % U64(5)).astype(np.int64)
        case "organ":
            return np.minimum(i, n - i)
        case "sawtooth":
            return i % 17
        case "roll":
            return (i + n // 2) % max(n, 1)
        case "nearly":
            return np.where(r % U64(20) == 0, (r >> U64(8)) % U64(max(n, 1)), i.astype(U64)).astype(
                np.int64
            )
        case "killer":
            return killer(n)
    raise ValueError(pattern)


PATTERNS = ["random", "special", "sorted", "reversed", "constant", "few", "organ", "sawtooth",
            "roll", "nearly", "killer"]

UINTS = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}
# Bits of: 0, -0, inf, -inf, two NaNs, max, min, the smallest subnormal and its
# negative, 1, -1, a NaN with a payload.
SPECIAL_BITS = {
    2: [0, 0x8000, 0x7C00, 0xFC00, 0x7E00, 0xFE00, 0x7BFF, 0xFBFF, 1, 0x8001, 0x3C00, 0xBC00, 0x7E01],
    4: [0, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00000, 0x7F7FFFFF, 0xFF7FFFFF, 1,
        0x80000001, 0x3F800000, 0xBF800000, 0x7FC00001],
    8: [0, 0x8000000000000000, 0x7FF0000000000000, 0xFFF0000000000000, 0x7FF8000000000000,
        0xFFF8000000000000, 0x7FEFFFFFFFFFFFFF, 0xFFEFFFFFFFFFFFFF, 1, 0x8000000000000001,
        0x3FF0000000000000, 0xBFF0000000000000, 0x7FF8000000000001],
}


def float_bits(size, pattern, x):
    """Bits of floating point numbers with the order of the ranks `x`."""
    if pattern == "random":
        return x.astype(U64).astype(UINTS[size])
    if pattern == "special":
        return np.array(SPECIAL_BITS[size], dtype=UINTS[size])[x.astype(U64) % U64(13)]
    if size == 2:
        return x.astype(np.uint16)
    return x.astype(f"f{size}").view(UINTS[size])


def build(dtype, pattern, n, seed):
    """An array of `n` items."""
    dtype = np.dtype(dtype)
    x = ranks(pattern, n, seed)
    kind, size = dtype.kind, dtype.itemsize
    if kind == "f":
        return float_bits(size, pattern, x).view(dtype)
    if kind == "c":
        half = size // 2
        parts = np.empty((n, 2), dtype=UINTS[half])
        if pattern in ("random", "special"):
            parts[:, 0] = float_bits(half, pattern, x)
            parts[:, 1] = float_bits(half, pattern, noise(n, seed + 1))
            # Equal real parts must occur.
            parts[1::4, 0] = parts[0:max(n - 1, 0):4, 0]
        else:
            parts[:, 0] = float_bits(half, pattern, x >> 2)
            parts[:, 1] = float_bits(half, pattern, x & 3)
        return parts.view(dtype).ravel()
    if kind in "SUV":
        chars = size // 4 if kind == "U" else size
        c = np.empty((n, chars), dtype=np.uint32)
        u = x.astype(U64)
        for j in range(chars):
            if pattern in ("random", "special"):
                c[:, j] = mix(u + U64(j)) % U64(7) * U64(40)
            else:
                k = chars - 1 - j
                c[:, j] = u // U64(200**k) % U64(200) if k < 8 else 0
        if kind == "U":
            return (c * np.uint32(1000)).view(dtype).ravel()
        return c.astype(np.uint8).view(dtype).ravel()
    if pattern == "special":
        if kind in "iu":
            info = np.iinfo(dtype)
            low, high = info.min, info.max
        elif kind == "b":
            low, high = 0, 1
        else:
            low, high = -(2**63), 2**63 - 1
        table = np.array([v % 2**64 for v in (low, high, 0, 1, high - 1, low + 1)], dtype=U64)
        r = x.astype(U64)
        x = np.where(r % U64(8) < 6, table[r % U64(8) % U64(6)], r >> U64(8))
    if kind == "b":
        return (x.astype(U64) % U64(2)).astype(np.uint8).view(bool)
    return x.astype(U64).astype(UINTS[size]).view(dtype)


NUMBERS = ["?", "u1", "i1", "u2", "i2", "u4", "i4", "u8", "i8", "f2", "f4", "f8", "c8", "c16",
           "M8[s]", "m8[s]"]
STRINGS = ["S1", "S3", "S8", "S20", "U1", "U4"]
GROUPS = [list(range(s, s + 10)) for s in range(0, 200, 10)] + [[200, 257, 300], [1000], [10000]]


# --- NumPy's kernels ----------------------------------------------------------


def legacy_kernels(dtype):
    """The C functions for `kind="heapsort"`, which np.sort no longer calls."""
    get = ctypes.pythonapi.PyCapsule_GetPointer
    get.restype, get.argtypes = ctypes.c_void_p, [ctypes.py_object, ctypes.c_char_p]
    api = ctypes.cast(get(np._core._multiarray_umath._ARRAY_API, None), ctypes.POINTER(ctypes.c_void_p))
    get_functions = ctypes.PYFUNCTYPE(ctypes.POINTER(ctypes.c_void_p), ctypes.py_object)(api[365])
    functions = get_functions(np.dtype(dtype))
    # PyArray_ArrFuncs: 21 casts, 12 other functions, sort[3], argsort[3]
    ptr, size = ctypes.c_void_p, ctypes.c_ssize_t
    sort = ctypes.CFUNCTYPE(ctypes.c_int, ptr, size, ptr)(functions[34])
    argsort = ctypes.CFUNCTYPE(ctypes.c_int, ptr, ptr, size, ptr)(functions[37])

    def heapsort(a):
        a = a.copy()
        assert sort(a.ctypes.data, a.size, None) == 0
        return a

    def aheapsort(a):
        idx = np.arange(a.size)
        assert argsort(a.ctypes.data, idx.ctypes.data, a.size, None) == 0
        return idx

    return heapsort, aheapsort


def operations(dtype):
    ops = {}
    for stable, desc in [(False, False), (False, True), (True, False), (True, True)]:
        name = "qs"[stable] + "ad"[desc]
        ops[name] = functools.partial(np.sort, stable=stable, descending=desc)
        ops["a" + name] = functools.partial(np.argsort, stable=stable, descending=desc)
    if np.dtype(dtype).kind not in "SU":
        ops["ha"], ops["aha"] = legacy_kernels(dtype)
    return ops


def group_digest(arrays):
    return functools.reduce(lambda h, a: combine(h, digest(a)), arrays, 0)


def seed_of(dtype_index, pattern, n):
    return 1000003 * dtype_index + 10007 * PATTERNS.index(pattern) + n


def sorts():
    for t, dtype in enumerate(NUMBERS + STRINGS):
        ops = operations(dtype)
        for pattern in PATTERNS:
            hashes = {name: [] for name in ["input", *ops]}
            for group in GROUPS:
                arrays = [build(dtype, pattern, n, seed_of(t, pattern, n)) for n in group]
                hashes["input"].append(group_digest(arrays))
                for name, op in ops.items():
                    hashes[name].append(group_digest([op(a) for a in arrays]))
                for a in arrays:
                    # These have become the same.
                    assert np.array_equal(a.argsort(kind="heapsort"), a.argsort(kind="quicksort"))
                    assert np.array_equal(a.argsort(kind="mergesort"), a.argsort(kind="stable"))
            yield {"dtype": dtype, "pattern": pattern,
                   **{k: golden.raw(np.array(v, dtype=U64)) for k, v in hashes.items()}}


def kth_lists(n, seed):
    r = [int(x) for x in noise(70, seed + 7)]
    return [sorted(ks) for ks in ([r[0] % n], [0], [n - 1], [max(n // 2 - 1, 0), n // 2],
                                  [r[1] % n, r[2] % n, n - 1], [x % n for x in r[3:]])]


SELECT_GROUPS = [list(range(max(s, 1), s + 10)) for s in range(0, 100, 10)] + [
    [150, 200, 257, 300, 513], [1000], [10000]]


def selections():
    for t, dtype in enumerate(NUMBERS + STRINGS):
        for pattern in PATTERNS:
            hashes = {"input": [], "part": [], "argpart": []}
            for group in SELECT_GROUPS:
                arrays = [build(dtype, pattern, n, seed_of(t, pattern, n)) for n in group]
                hashes["input"].append(group_digest(arrays))
                cases = [(a, k) for a in arrays for k in kth_lists(a.size, a.size)]
                hashes["part"].append(group_digest([np.partition(a, k) for a, k in cases]))
                hashes["argpart"].append(group_digest([np.argpartition(a, k) for a, k in cases]))
            yield {"dtype": dtype, "pattern": pattern,
                   **{k: golden.raw(np.array(v, dtype=U64)) for k, v in hashes.items()}}


SEARCH_SIZES = [*range(0, 70), 100, 127, 128, 129, 1000]


def searches():
    for t, dtype in enumerate(NUMBERS + STRINGS):
        for pattern in PATTERNS:
            hashes = {"input": 0, "sorted": 0, "unsorted": 0, "sorter": 0, "bad_sorter": 0}
            for n in SEARCH_SIZES:
                a = build(dtype, pattern, n, seed_of(t, pattern, n))
                m = n % 23 + 3
                order = np.argsort(a, stable=True)
                # Some keys are in the array, some follow in the order of it.
                keys = np.concatenate([build(dtype, pattern, m, seed_of(t, pattern, n) + 5), a[:m],
                                       a[order][:m]])
                hashes["input"] = combine(hashes["input"], digest(keys))
                for side in ("left", "right"):
                    for name, found in [
                        ("sorted", np.searchsorted(a[order], keys, side)),
                        # Pointless, but NumPy gives an answer.
                        ("unsorted", np.searchsorted(a, keys, side)),
                        ("sorter", np.searchsorted(a, keys, side, sorter=order)),
                    ]:
                        hashes[name] = combine(hashes[name], digest(found))
                    for bad in (n, -1):
                        if n == 0:
                            continue
                        sorter = order.copy()
                        sorter[n // 3] = bad
                        try:
                            found = digest(np.searchsorted(a, keys, side, sorter=sorter))
                        except ValueError as e:
                            assert str(e) == "Sorter index out of range."
                            found = 0
                        hashes["bad_sorter"] = combine(hashes["bad_sorter"], found)
            yield {"dtype": dtype, "pattern": pattern, **{k: f"{v:016x}" for k, v in hashes.items()}}


# --- objects: the sequence of comparisons counts ------------------------------


class Item:
    """An object whose comparisons are recorded and follow a rule of any quality."""

    __slots__ = ("id", "value")
    log = 0
    calls = 0
    rule = None

    def __init__(self, id, value):
        self.id, self.value = id, value

    def compare(self, other, greater):
        cls = type(self)
        cls.calls += 1
        cls.log = combine(cls.log, self.id << 33 | other.id << 1 | greater)
        return cls.rule(self.value, other.value, greater)

    def __lt__(self, other):
        return self.compare(other, False)

    def __gt__(self, other):
        return self.compare(other, True)


def chaos(a, b, greater):
    x = (a * 1000003 + b * 7919 + greater) % 2**64
    x = (x ^ x >> 30) * 0xBF58476D1CE4E5B9 % 2**64
    x = (x ^ x >> 27) * 0x94D049BB133111EB % 2**64
    return (x ^ x >> 31) % 5 < 2


RULES = {
    "order": lambda a, b, greater: a > b if greater else a < b,
    # Multiples of 7 behave like NaNs: not ordered against anything.
    "partial": lambda a, b, greater: a % 7 != 0 and b % 7 != 0 and (a > b if greater else a < b),
    "always": lambda a, b, greater: not greater,
    "never": lambda a, b, greater: False,
    "greater": lambda a, b, greater: greater,
    "chaos": chaos,
}
OBJECT_SIZES = [*range(0, 40), 63, 64, 65, 100, 200, 300, 1000]


def objects():
    def items(values, start=0):
        a = np.empty(len(values), dtype=object)
        a[:] = [Item(start + i, int(v)) for i, v in enumerate(values)]
        return a

    def ids(a):
        return np.array([x.id for x in a], dtype=np.int64)

    def recorded(f):
        Item.log = Item.calls = 0
        result = f()
        return [f"{digest(result):016x}", f"{Item.log:016x}", Item.calls]

    for rule, function in RULES.items():
        Item.rule = staticmethod(function)
        for pattern in ("random", "sorted", "reversed", "few", "roll", "nearly", "killer"):
            out = {}
            for n in OBJECT_SIZES:
                a = items(ranks(pattern, n, n) % 1000 if pattern == "random" else ranks(pattern, n, n))
                keys = items([x.value for x in a[: n // 2]] + [3, 500, 4], start=n)
                order = np.argsort(np.array([x.value for x in a], dtype=np.int64), stable=True)
                for name, f in {
                    "quick": lambda: ids(np.sort(a, stable=False)),
                    "stable": lambda: ids(np.sort(a, stable=True)),
                    "aquick": lambda: np.argsort(a, stable=False),
                    "astable": lambda: np.argsort(a, stable=True),
                    "left": lambda: np.searchsorted(a, keys, "left"),
                    "right": lambda: np.searchsorted(a, keys, "right"),
                    "aleft": lambda: np.searchsorted(a, keys, "left", sorter=order),
                    "aright": lambda: np.searchsorted(a, keys, "right", sorter=order),
                }.items():
                    result, log, calls = recorded(f)
                    if calls == 0:
                        log = f"{0:016x}"
                    old = out.get(name, [0, 0, 0])
                    out[name] = [combine(old[0], int(result, 16)), combine(old[1], int(log, 16)),
                                 old[2] + calls]
            yield {"rule": rule, "pattern": pattern,
                   **{k: [f"{v[0]:016x}", f"{v[1]:016x}", v[2]] for k, v in out.items()}}


golden.write_records(CRATE, "k_sort", sorts())
golden.write_records(CRATE, "k_sort_select", selections())
golden.write_records(CRATE, "k_sort_search", searches())
golden.write_records(CRATE, "k_sort_objects", objects())
