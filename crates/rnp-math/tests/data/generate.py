"""Writes the files in this directory: results and floating point flags of NumPy.

Run it with stock NumPy 2.5.3 on x86-64 Linux, on a CPU with AVX2:

    python generate.py path/to/numpy/_core/tests/data

The argument is where NumPy's source keeps its umath-validation-set files. The format
is described in ../common/mod.rs, which reads it. All types are given by their
character codes; `q` and `Q` stand for 64-bit integers.
"""

import glob
import itertools
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
INTS = "bBiIqQ"
DISABLED = {
    # The C library for everything.
    "baseline": "X86_V3 X86_V4 AVX512_ICL AVX512_SPR",
    # NumPy's own AVX2 code, but not Intel's SVML, which needs AVX-512.
    "avx2": "X86_V4 AVX512_ICL AVX512_SPR",
}

pending = [0]


def on_error(_, flags):
    pending[0] |= flags


def values(char, kind):
    """The arguments of functions of one (`unary`), two or three variables."""
    if char in INTS:
        info = np.iinfo(char)
        some = [info.min, info.max, 0, 1, 7]
        some += [-1, -2, -7] if info.min else [info.bits - 1, info.bits, 100]
        some += [info.min + 1, info.max // 3]
        return np.array(some[:5] if kind == "ternary" else some, char)
    if char in "FD":
        real = {"F": "f", "D": "d"}[char]
        large = np.finfo(real).max
        if kind == "unary":
            parts = [0.0, -0.0, 1, -3.25, np.inf, np.nan, large, -np.inf]
            parts = parts[:6] if char == "F" else parts
            pairs = list(itertools.product(parts, parts))
        else:
            inf, nan = np.inf, np.nan
            pairs = [(0, 0), (0.5, -3.25), (inf, 1), (3, nan), (0.5, 2), (-0.0, 1), (-2, 0),
                     (-inf, nan), (nan, 0), (large, 2)]
            pairs = pairs[:5] if kind == "ternary" else pairs
        out = np.empty(len(pairs), char)
        out.real, out.imag = np.array(pairs, real).T
        return out
    info = np.finfo(char)
    subnormal, normal, large = info.smallest_subnormal, info.smallest_normal, info.max
    if kind == "unary":
        some = [0, 1, 0.5, 1e-3, 0.7, 1.5, 2.5, 7.25, 88, 104, 1000, 710, 746, np.pi,
                1 + info.eps, 1 - info.eps / 2, large, normal, subnormal, np.inf, np.nan]
        some = [sign * x for x in some for sign in (1, -1)][:-1]
    elif kind == "binary":
        some = [0.0, -0.0, np.inf, -np.inf, np.nan, 1, 0.5, -2, 3, -7.25, large, -subnormal]
    else:
        some = [0.0, -0.0, 1, -np.inf, np.nan, 2.5]
    return np.array(some, char)


def functions():
    """The functions to call and the types of their arguments and results."""
    unary = """sqrt rint floor ceil trunc sin cos tan arcsin arccos arctan sinh cosh tanh
        arcsinh arccosh arctanh exp exp2 expm1 log log2 log10 log1p cbrt absolute negative
        sign square reciprocal deg2rad rad2deg spacing""".split()
    binary = """floor_divide remainder fmod power hypot arctan2 copysign nextafter logaddexp
        logaddexp2 heaviside maximum minimum fmax fmin""".split()
    comparisons = "equal not_equal less less_equal greater greater_equal".split()
    logical = "logical_and logical_or logical_xor".split()
    for t in "dfe":
        for name in unary:
            yield name, t, t
        for name in binary + (["float_power"] if t == "d" else []):
            yield name, 2 * t, t
        for name in "isnan isinf isfinite signbit logical_not".split():
            yield name, t, "?"
        for name in logical + (comparisons if t == "e" else []):
            yield name, 2 * t, "?"
        yield "divmod", 2 * t, 2 * t
        yield "modf", t, 2 * t
        yield "frexp", t, t + "i"
        yield "clip", 3 * t, t
    for t in "DF":
        for name in """exp log sqrt sin cos tan sinh cosh tanh arcsin arccos arctan arcsinh
                arccosh arctanh exp2 expm1 log2 log10 log1p square reciprocal negative
                conjugate sign rint""".split():
            yield name, t, t
        for name in "multiply divide power maximum minimum fmax fmin".split():
            yield name, 2 * t, t
        for name in comparisons:
            yield name, 2 * t, "?"
        for name in "isnan isinf isfinite".split():
            yield name, t, "?"
        yield "absolute", t, t.lower()
        yield "clip", 3 * t, t
    for t in INTS:
        for name in """floor_divide remainder fmod gcd lcm left_shift right_shift maximum
                minimum""".split():
            yield name, 2 * t, t
        yield "divmod", 2 * t, 2 * t
        for name in "negative absolute sign square reciprocal".split():
            yield name, t, t
        yield "bitwise_count", t, "B"
        yield "clip", 3 * t, t


def write(file, name, columns):
    """Appends a block: a line with the name and the types, then the columns."""
    chars = "".join(column.dtype.char.replace("l", "q").replace("L", "Q") for column in columns)
    file.write(f"{name} {chars} {len(columns[0])}\n".encode())
    for column in columns:
        file.write(column.astype(column.dtype.newbyteorder("<")).tobytes())


def call(function, arguments, outputs):
    """Calls a function for one element after the other and returns results and flags.

    Every element is repeated to fill whole vectors. Without that `fmax(0.0, -0.0)` and
    `fmin(0.0, -0.0)` depend on the length of the array.
    """
    n = len(arguments[0])
    columns = [np.empty(n, char) for char in outputs]
    flags = np.empty(n, "B")
    for i in range(n):
        pending[0] = 0
        results = function(*(np.repeat(a[i], 64) for a in arguments))
        flags[i] = pending[0]
        for column, result in zip(columns, results if len(outputs) > 1 else [results]):
            column[i] = result[0]
    return [*columns, flags]


def combinations(char, count):
    """All combinations of `count` arguments, the last of which varies fastest."""
    some = values(char, ("unary", "binary", "ternary")[count - 1])
    return [np.ascontiguousarray(x.ravel()) for x in np.meshgrid(*count * [some], indexing="ij")]


def baseline():
    with open(os.path.join(HERE, "ufuncs.bin"), "wb") as file:
        for char in "dfeDF" + INTS:
            for kind in ("unary", "binary", "ternary"):
                write(file, kind, [values(char, kind)])
        for name, inputs, outputs in functions():
            ufunc = np._core.umath.clip if name == "clip" else getattr(np, name)
            arguments = combinations(inputs[0], len(inputs))
            write(file, f"{name}/{inputs}", call(ufunc, arguments, outputs))
        # The exponents are of another type.
        for char in "dfe":
            x = np.repeat(values(char, "ternary"), 8)
            n = np.tile(np.array([0, 1, -1, 30, -30, 2000, -2000, 2**31 - 1], "i"), 6)
            write(file, f"ldexp/{char}i", [x, n, *call(np.ldexp, [x, n], char)])
        a = np.array([-(2**63), -1, 0, 1, 2**63 - 1], "q")
        b = np.array([0, 1, 2**63 - 1, 2**63, 2**64 - 1], "Q")
        a, b = np.repeat(a, 5), np.tile(b, 5)
        for name in "equal not_equal less less_equal greater greater_equal".split():
            write(file, f"{name}/qQ", [a, b, getattr(np, name)(a, b)])

        # Pairwise summation of the first `n` elements of `x`, and of every other one.
        i = np.arange(2000)
        for char in "dfeDF":
            x = (i * 7919 % 1009 - 500) / 3 * 2.0 ** (i % 7)
            x = (x + 1j * x[::-1] if char in "DF" else x).astype(char)
            n = np.r_[0:20, 127:140, 255, 256, 257, 1000]
            sums = [np.array([np.add.reduce(x[: s * m : s]) for m in n], char) for s in (1, 2)]
            write(file, f"add.reduce/{char}", [n.astype("i"), *sums])


def avx2():
    rng = np.random.default_rng(1)
    with open(os.path.join(HERE, "simd.bin"), "wb") as file:
        for char in "fd":
            some = values(char, "unary")
            scales = [1e-10, 0.1, 1, 10, 100]
            x = np.concatenate([some, *(rng.normal(size=30) * s for s in scales), [1e5, 1e6, 1e10]])
            x = x.astype(char)
            for name in ["exp", "log", "sin", "cos", "tanh"] if char == "f" else ["tanh"]:
                write(file, f"{name}/{char}", [x, *call(getattr(np, name), [x], char)])
        for char in "FD":
            some = values(char, "unary")
            noise = rng.normal(size=20) + 1j * rng.normal(size=20)
            x = np.concatenate([some, noise.astype(char)])
            y = rng.permutation(x)
            write(file, f"multiply/{char}", [x, y, *call(np.multiply, [x, y], char)])
            write(file, f"square/{char}", [x, *call(np.square, [x], char)])
            write(file, f"absolute/{char}", [x, *call(np.absolute, [x], char.lower())])


def accuracy(directory):
    """Every twentieth row of NumPy's tables of correctly rounded results."""
    with open(os.path.join(HERE, "accuracy.bin"), "wb") as file:
        for path in sorted(glob.glob(os.path.join(directory, "umath-validation-set-*.csv"))):
            name = os.path.basename(path)[len("umath-validation-set-") : -len(".csv")]
            with open(path) as table:
                rows = [row.split(",") for row in table if row[0] not in "$#"][1:]
            for char, dtype, bits in ("f", "np.float32", "I"), ("d", "np.float64", "Q"):
                some = [row for row in rows if row[0] == dtype][::20]
                x, y = (np.array([int(row[i], 16) for row in some], bits).view(char) for i in (1, 2))
                limit = np.array([max(int(row[3]) for row in some)] * len(some), "B")
                write(file, f"{name}/{char}", [x, y, limit])


if __name__ == "__main__":
    assert np.__version__ == "2.5.3"
    np.seterrcall(on_error)
    np.seterr(all="call")
    if sys.argv[1] in DISABLED:
        globals()[sys.argv[1]]()
    else:
        accuracy(sys.argv[1])
        for mode, features in DISABLED.items():
            environment = {**os.environ, "NPY_DISABLE_CPU_FEATURES": features}
            subprocess.run([sys.executable, __file__, mode], env=environment, check=True)
