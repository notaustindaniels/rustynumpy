"""Writes the *.txt files of this directory with NumPy 2.5.3 on x86-64 Linux.

    python generate.py

The inputs are pseudo-random arrays, which `../reference.rs` generates in the same way.
The files have digests of what NumPy makes of them. A digest covers the results for arrays
of several lengths.

NumPy orders equal elements differently depending on the vector instructions of the CPU,
so the results for numbers are recorded for all five variants of its code. That takes a
machine that has AVX512-FP16.
"""

import ctypes
import json
import os
import subprocess
import sys

# What to pretend that the machine does not have, in the order of `SimdLevel`.
LEVELS = [
    "X86_V3 X86_V4 AVX512_ICL AVX512_SPR",
    "X86_V4 AVX512_ICL AVX512_SPR",
    "AVX512_ICL AVX512_SPR",
    "AVX512_SPR",
    "",
]
HERE = os.path.dirname(os.path.abspath(__file__))
if __name__ == "__main__" and len(sys.argv) == 1:
    recorded = []
    for level, disabled in enumerate(LEVELS):
        environ = os.environ | {"NPY_DISABLE_CPU_FEATURES": disabled}
        if not disabled:
            del environ["NPY_DISABLE_CPU_FEATURES"]
        command = [sys.executable, os.path.abspath(__file__), str(level)]
        recorded.append(json.loads(subprocess.check_output(command, env=environ)))
    lines = []
    for name in recorded[0]["numbers"]:
        digests = [r["numbers"][name] for r in recorded]
        # A result that is the same as that of the previous level is written as "=".
        shown = [d if i == 0 or d != digests[i - 1] else "=" for i, d in enumerate(digests)]
        lines.append(" ".join([name, *shown]))
    texts = {"numbers.txt": lines} | {
        f"{key}.txt": [" ".join(x) for x in recorded[0][key].items()]
        for key in ("strings", "records", "lexsort")
    }
    for r in recorded:
        assert all(r[key] == recorded[0][key] for key in ("strings", "records", "lexsort"))
    for file, lines in texts.items():
        with open(os.path.join(HERE, file), "w") as f:
            f.write("\n".join(lines) + "\n")
    sys.exit()

import numpy as np
from numpy._core import _multiarray_umath as umath

assert np.__version__ == "2.5.3"
LEVEL = int(sys.argv[1])
FEATURES = ("X86_V3", "X86_V4", "AVX512_ICL", "AVX512_SPR")
assert [umath.__cpu_features__[f] for f in FEATURES] == [LEVEL >= i for i in range(1, 5)]

# --- Inputs ---------------------------------------------------------------------------

GOLDEN = 0x9E3779B97F4A7C15
MASK = 2**64 - 1


def mix(z):
    """The output function of splitmix64, for integers and arrays."""
    m = MASK if isinstance(z, int) else np.uint64(MASK)
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & m
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & m
    return z ^ (z >> 31)


def stream(seed, n):
    """`n` random numbers that depend on all numbers in `seed`."""
    state = 0
    for part in seed:
        state = mix((state ^ part) + GOLDEN & MASK)
    return mix(np.arange(1, n + 1, dtype="u8") * np.uint64(GOLDEN) + np.uint64(state))


TYPES = ["?", "i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", "f2", "f4", "f8", "c8", "c16", "M8[s]"]
PATTERNS = ["bits", "special", "few", "runs", "many"]
# For floats only: elements that are equal but not the same, one kind at a time.
FLOAT_PATTERNS = ["zeros", "nans"]
SIZES = [0, 1, 2, 3, 5, 8, 15, 16, 17, 20, 31, 33, 64, 100, 129, 200, 257, 500, 513, 1000, 1025, 3000]


def special_bits(dtype):
    """Zeros of both signs, the ends of the range and several NaN."""
    top = 1 << 8 * dtype.itemsize - 1
    if dtype.kind == "f":
        inf = int(np.array(np.inf, dtype).view(f"u{dtype.itemsize}"))
        positive = [0, 1, inf - 1, inf, inf + 1, top - 1]
        return positive + [x | top for x in positive]
    return [0, 1, 2, top - 1, top, top + 1, 2 * top - 1]


def numbers(type_index, pattern, n, salt=0):
    dtype = np.dtype(TYPES[type_index])
    part = np.dtype(f"f{dtype.itemsize // 2}") if dtype.kind == "c" else dtype
    count = n * (dtype.itemsize // part.itemsize)
    x = stream((type_index, (PATTERNS + FLOAT_PATTERNS).index(pattern), n, salt), count)
    i = np.arange(count, dtype="u8")
    if dtype.kind == "b":
        return (x & 1).astype("u1").view("?")
    unsigned = np.dtype(f"u{part.itemsize}")
    if pattern == "bits":
        return x.astype(unsigned).view(dtype)
    if pattern == "special":
        table = np.array(special_bits(part), "u8")
        return table[x % len(table)].astype(unsigned).view(dtype)
    if pattern in ("zeros", "nans"):
        inf, one = (int(np.array(y, part).view(unsigned)) for y in (np.inf, 1))
        top = 1 << 8 * part.itemsize - 1
        zeros, nans = [0, top, one, one | top], [inf + 1, inf + 2, inf + 1 | top, 0, one, one | top]
        table = np.array(zeros if pattern == "zeros" else nans, "u8")
        return table[x % len(table)].astype(unsigned).view(dtype)
    if pattern == "few":
        values = (x % 5).astype("i8") - 2
    elif pattern == "runs":
        up = i % 97
        values = (np.where(i // 97 % 2 == 1, 96 - up, up) * 3 + x % 2).astype("i8")
    else:
        values = (x % 2049).astype("i8") - 1024
    if part.kind == "f":
        # All of these are exact.
        return (values / 8).astype(part).view(dtype)
    return values.view("u8").astype(unsigned).view(dtype)


STRINGS = ["S", "U", ">U"]


def strings(kind, size, n, salt=0):
    """Strings of `size` bytes with a prefix that most of them share."""
    unit = 1 if kind == "S" else 4
    length = size // unit
    x = stream((100 + STRINGS.index(kind), size, n, salt), n * length)
    rare = x >> 16 & (0xFF if kind == "S" else 0x10FFFF)
    c = np.where((x >> 32) % 8 > 0, 97 + x % 3, rare)
    first_half = np.arange(n * length) % length < length // 2
    c = np.where(first_half & ((x >> 40) % 64 > 0), 97, c)
    return c.astype("u1" if kind == "S" else kind.replace("U", "u4")).view(f"{kind}{length}")


# The second field is not aligned, and there are unused bytes before it and at the end.
RECORD = np.dtype({
    "names": ["a", "b", "c"], "formats": ["<i2", "<f8", "S3"], "offsets": [0, 3, 11], "itemsize": 16,
})


def records(n, salt=0):
    x = stream((200, n, salt), n)
    r = np.zeros(n, RECORD)
    r["a"] = (x % 4).astype("i2") - 2
    b = ((x >> 8) % 6).astype("f8")
    r["b"] = np.where(b == 5, np.nan, b)
    r["c"] = np.array([b"", b"a", b"ab", b"\xff"], "S3")[x >> 16 & 3]
    return r


# --- Digests --------------------------------------------------------------------------


class Digest:
    def __init__(self):
        self.sum, self.position = 0, 0

    def update(self, a):
        """Adds the bits of all elements, or the bytes of strings, or all fields of records."""
        if a.dtype.names:
            # NumPy does not copy the bytes between the fields, which are random therefore.
            for field in a.dtype.names:
                self.update(a[field])
            return
        size = {"S": 1, "U": 1, "c": a.dtype.itemsize // 2}.get(a.dtype.kind, a.dtype.itemsize)
        words = np.frombuffer(a.tobytes(), f"u{size}").astype("u8")
        i = np.arange(self.position + 1, self.position + len(words) + 1, dtype="u8")
        self.sum = self.sum + int(mix(words + i * np.uint64(GOLDEN)).sum()) & MASK
        self.position += len(words)

    def __str__(self):
        return f"{self.sum:016x}"


def is_sorted(a):
    a = a[~np.isnan(a)]
    return (a[1:] >= a[:-1]).all()


# --- Operations -----------------------------------------------------------------------

# Heapsort is only available in the legacy table of C functions.
p, z = ctypes.c_void_p, ctypes.c_ssize_t
ctypes.pythonapi.PyCapsule_GetPointer.restype = p
ctypes.pythonapi.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
API = ctypes.cast(ctypes.pythonapi.PyCapsule_GetPointer(umath._ARRAY_API, None), ctypes.POINTER(p))
PyDataType_GetArrFuncs = ctypes.PYFUNCTYPE(p, ctypes.py_object)(API[365])
SORT, ARGSORT, HEAPSORT = 33, 36, 1


def heapsort(a):
    table = ctypes.cast(PyDataType_GetArrFuncs(a.dtype), ctypes.POINTER(p))
    a = a.copy()
    if len(a) > 1:
        ctypes.PYFUNCTYPE(ctypes.c_int, p, z, p)(table[SORT + HEAPSORT])(a.ctypes.data, len(a), None)
    return a


def aheapsort(a):
    table = ctypes.cast(PyDataType_GetArrFuncs(a.dtype), ctypes.POINTER(p))
    i = np.arange(len(a))
    if len(a) > 1:
        function = ctypes.PYFUNCTYPE(ctypes.c_int, p, p, z, p)(table[ARGSORT + HEAPSORT])
        function(a.ctypes.data, i.ctypes.data, len(a), None)
    return i


def one(n):
    return [n // 3]


def several(n):
    return [0, n // 7, n // 2, n // 2, n - 1]


SORTS = {
    "sort": lambda a: np.sort(a),
    "stable_sort": lambda a: np.sort(a, stable=True),
    "argsort": lambda a: np.argsort(a),
    "stable_argsort": lambda a: np.argsort(a, stable=True),
}
DESCENDING_SORTS = {
    "sort_descending": lambda a: np.sort(a, descending=True),
    "stable_sort_descending": lambda a: np.sort(a, stable=True, descending=True),
    "argsort_descending": lambda a: np.argsort(a, descending=True),
    "stable_argsort_descending": lambda a: np.argsort(a, stable=True, descending=True),
}
HEAPSORTS = {"heapsort": heapsort, "aheapsort": aheapsort}
PARTITIONS = {
    "partition_one": lambda a: np.partition(a, one(len(a))),
    "partition_several": lambda a: np.partition(a, several(len(a))),
    "argpartition_one": lambda a: np.argpartition(a, one(len(a))),
    "argpartition_several": lambda a: np.argpartition(a, several(len(a))),
}


def search(a, keys):
    order = np.argsort(a, stable=True)
    ordered = a[order]
    for side in ("left", "right"):
        yield np.searchsorted(ordered, keys, side=side)
        yield np.searchsorted(a, keys, side=side, sorter=order)


def record_all(out, name, arrays, keys, operations):
    """Adds one entry for each of the operations and for a search to `out`."""
    for operation, function in operations.items():
        digest = Digest()
        for a in arrays:
            if "partition" in operation and len(a) == 0:
                continue
            result = function(a)
            # The vector code for AVX512_ICL has a bug that can leave float16 unsorted.
            assert operation != "sort" or a.dtype != np.dtype("f2") or is_sorted(result)
            digest.update(result)
        out[f"{name} {operation}"] = str(digest)
    digest = Digest()
    for a, k in zip(arrays, keys):
        for found in search(a, k):
            digest.update(found)
    out[f"{name} searchsorted"] = str(digest)


def keys_for(n):
    return 40 + n // 8


result = {"numbers": {}, "strings": {}, "records": {}, "lexsort": {}}
for t, name in enumerate(TYPES):
    for pattern in PATTERNS + (FLOAT_PATTERNS if np.dtype(name).kind in "fc" else []):
        arrays = [numbers(t, pattern, n) for n in SIZES]
        keys = [numbers(t, pattern, keys_for(n), 1) for n in SIZES]
        operations = SORTS | DESCENDING_SORTS | HEAPSORTS | PARTITIONS
        record_all(result["numbers"], f"{name} {pattern}", arrays, keys, operations)

STRING_SIZES = [0, 1, 2, 17, 24, 25, 60, 300, 1200]
for kind in STRINGS:
    for size in [1, 2, 3, 4, 5, 7, 8, 9, 12, 13, 16, 17, 24, 40] if kind == "S" else [4, 8, 12, 16, 20, 40]:
        arrays = [strings(kind, size, n) for n in STRING_SIZES]
        keys = [strings(kind, size, keys_for(n), 1) for n in STRING_SIZES]
        operations = SORTS | DESCENDING_SORTS | PARTITIONS
        record_all(result["strings"], f"{kind} {size}", arrays, keys, operations)

arrays = [records(n) for n in STRING_SIZES]
keys = [records(keys_for(n), 1) for n in STRING_SIZES]
# There is no descending order for structured arrays.
record_all(result["records"], "record", arrays, keys, SORTS | PARTITIONS)

# The keys are written as type:pattern:stride:swapped, where the stride is a multiple of the
# size of an element, and strings have their size in place of the pattern.
for case in range(60):
    r = [int(x) for x in stream((300, case), 40)]
    n = [2, 30, 200, 1000][r[0] % 4]
    names, given, native = [], [], []
    for k in range(1 + r[1] % 4):
        pick, t, pattern, step, swapped, size = r[4 + 8 * k:][:6]
        step, swapped = [1, 1, 2, -1, -3][step % 5], swapped % 2
        if pick % 4 == 0:
            kind = "SU"[t % 2]
            size = [1, 4, 8, 12, 20][size % 5] * (4 if kind == "U" else 1)
            a, name = strings(kind, size, n, k), f"{kind}:{size}"
        else:
            t %= len(TYPES)
            pattern = PATTERNS[1 + pattern % 3]
            a, name = numbers(t, pattern, n, k), f"{TYPES[t]}:{pattern}"
        key = np.zeros((n, abs(step)), a.dtype.newbyteorder(">" if swapped else "<"))
        key = key[:, 0] if step > 0 else key[::-1, 0]
        key[:] = a
        assert key.strides == (step * a.itemsize,)
        names.append(f"{name}:{step}:{swapped}")
        given.append(key)
        native.append(a)
    # NumPy misinterprets some byte-swapped keys, so there are two results.
    digests = [Digest(), Digest()]
    digests[0].update(np.lexsort(given))
    digests[1].update(np.lexsort(native))
    result["lexsort"][f"{case} {n} {','.join(names)}"] = f"{digests[0]} {digests[1]}"

print(json.dumps(result))
