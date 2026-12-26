"""Golden cases for products, squares and absolute values of complex numbers.

NumPy has several versions of these loops, which round differently, and the memory layout
decides which one runs. So there is a file for every level of the CPU: arith_base, arith_v3
and arith_v4. This program runs itself with NPY_DISABLE_CPU_FEATURES set to make them; it
needs a CPU with AVX-512.
"""

import os
import subprocess
import sys

LEVELS = {
    "base": "X86_V3 X86_V4 AVX512_ICL AVX512_SPR",
    "v3": "X86_V4 AVX512_ICL AVX512_SPR",
    "v4": "",
}
if "--level" not in sys.argv:
    for level, disabled in LEVELS.items():
        env = dict(os.environ, NPY_DISABLE_CPU_FEATURES=disabled)
        subprocess.run([sys.executable, *sys.argv, "--level", level], check=True, env=env)
    sys.exit()
level = sys.argv[sys.argv.index("--level") + 1]

from golden import *  # noqa: E402
import numpy as np  # noqa: E402
from numpy._core._multiarray_umath import __cpu_features__  # noqa: E402

assert (__cpu_features__["X86_V3"], __cpu_features__["X86_V4"]) == (level != "base", level == "v4")

g = Golden("core", "arith_" + level)
rng = g.rng


def numbers(t, n):
    a = rng.normal(size=(n, 2)) * 10.0 ** rng.integers(-3, 4, (n, 1))
    return a.view("D")[:, 0].astype(t)


def strided(a, step):
    """The elements of `a` in memory with this step."""
    out = np.zeros(max(1, abs(step) * len(a)), a.dtype)[::step][: len(a)]
    out[...] = a
    return out


for t in "FD":
    real = t.lower()
    special_values = special(t)
    for name, ufunc in [("square", np.square), ("absolute", np.absolute),
                        ("multiply", np.multiply)]:
        out_type = real if name == "absolute" else t

        def record(*args, n, out_step=1, **kw):
            g.case(name, ufunc, *args, out=np.zeros(max(1, n * abs(out_step)), out_type)
                   [::out_step][:n], mutates=("out",), **kw)

        steps = [(1, 1), (2, 1), (1, 2), (3, 2), (-1, 1), (1, -1), (-1, -1), (-2, 1), (2, -3)]
        for n in [1, 2, 3, 4, 5, 9, 16, 17, 35]:
            for i, o in steps:
                a = strided(numbers(t, n), i)
                if name != "multiply":
                    record(a, n=n, out_step=o)
                    continue
                for j in (1, 2, -1):
                    record(a, strided(numbers(t, n), j), n=n, out_step=o)
                record(a, numbers(t, 1)[0], n=n, out_step=o)
                record(numbers(t, 1)[0], a, n=n, out_step=o)
        for n in [0, 1, 7, 40]:
            a = numbers(t, n)
            g.case(name, ufunc, *[a] * ufunc.nin)
        g.case(name, ufunc, *[numbers(t, 1)[0]] * ufunc.nin)
        if ufunc.nin == 1:
            a = special_values
            g.case(name, ufunc, a)
            g.case(name, ufunc, a[::-1])
            for x in a:
                g.case(name, ufunc, x)
            a = numbers(t, 24).reshape(4, 6)
            for x in layouts(a):
                g.case(name, ufunc, x)
            g.case(name, ufunc, numbers(t, 3000))
        if name != "absolute":
            changed = (*range(ufunc.nin), "out")
            for n in (2, 5, 20):
                for part in (slice(None), slice(None, None, -1)):
                    a = numbers(t, n)
                    g.case(name, ufunc, *[a[part]] * ufunc.nin, out=a, mutates=changed)
                a = numbers(t, n + 1)
                g.case(name, ufunc, *[a[1:]] * ufunc.nin, out=a[:-1], mutates=changed)
                a = numbers(t, n + 1)
                g.case(name, ufunc, *[a[:-1]] * ufunc.nin, out=a[1:], mutates=changed)
        else:
            # The output is in the memory of the input: before it, after it or at the same place.
            for n in (2, 5, 20):
                for m, start in [(n, 0), (n, n), (n - 1, 0), (n - 1, n), (n // 2, 0), (n // 2, n)]:
                    for part in (slice(n - m, None), slice(None, m), slice(None, -m - 1, -1)):
                        a = numbers(t, n)
                        g.case(name, ufunc, a[part], out=a.view(real)[start:][:m],
                               mutates=(0, "out"))

# Zeros, infinities and NaNs in short arrays, where a compiler that puts one number into a vector
# would calculate with whatever is in its unused half.
parts = [0.0, 1.0, -2.0, np.inf, -np.inf, np.nan]
numbers_of_parts = np.array([complex(x, y) for x in parts for y in parts])
for t in "FD":
    a = numbers_of_parts.astype(t)
    for b in [a.conj(), np.roll(a, 16)]:
        for n in (1, 3):
            for i in range(0, len(a), n):
                x, y = a[i : i + n].copy(), b[i : i + n].copy()
                g.case("multiply", np.multiply, x, y)
                g.case("multiply", np.multiply, x, y[::-1])
                g.case("multiply", np.multiply, x[::-1], strided(y, 2))
g.save()
