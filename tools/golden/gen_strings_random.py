"""Golden cases for numpy.strings on random arrays: loops of the string ufuncs and what
strings.py puts around them."""

from golden import *  # must come before numpy
import numpy as np

from string_arrays import *

g = Golden("core", "strings_random", duplicates="skip")
rng = g.rng
S = np.strings

PREDICATES = "isalpha isalnum isdigit isspace islower isupper istitle str_len".split()
for kind in "SU":
    for name in PREDICATES + ["isdecimal", "isnumeric"] * (kind == "U"):
        for i in range(12):
            letters = [None, "aB ", "A1", "\t ", "\xb2\u0664\u2155" if kind == "U" else "09"]
            (a,) = operands(rng, kind, 1, letters[i % 5])
            g.case(name, getattr(S, name), a)

    for name in "find rfind index rindex count startswith endswith".split():
        for i in range(60):
            a, sub = operands(rng, kind, 2)
            args = []
            if i % 3:
                args.append(integers(rng, a.shape, -7, 9))
            if i % 3 == 2:
                args.append(None if i % 4 == 0 else integers(rng, a.shape, -7, 12))
            g.case(name, getattr(S, name), a, sub, *args)

    for name in "lstrip rstrip strip".split():
        for i in range(12):
            (a,) = operands(rng, kind, 1)
            g.case(name, getattr(S, name), a)
        for i in range(25):
            a, chars = operands(rng, kind, 2)
            g.case(name, getattr(S, name), a, chars)

    for name in "center ljust rjust".split():
        for i in range(25):
            (a,) = operands(rng, kind, 1)
            args = [integers(rng, a.shape, -2, 14)]
            if i % 2:
                fill = strings(rng, "SU"[rng.integers(2)], a.shape[1:], 1, "ab*")
                fill[fill == fill.dtype.type()] = "-" if fill.dtype.char == "U" else b"-"
                args.append(laid_out(rng, fill))
            g.case(name, getattr(S, name), a, *args)

    for i in range(30):
        (a,) = operands(rng, kind, 1, "+-01a" if i % 2 else None)
        g.case("zfill", S.zfill, a, integers(rng, a.shape, -2, 14))
        (a,) = operands(rng, kind, 1, "\ta\r\nb" if i % 4 else None)
        args = [integers(rng, a.shape, -2, 12)] if i % 3 else []
        g.case("expandtabs", S.expandtabs, a, *args)
        (a,) = operands(rng, kind, 1)
        g.case("multiply", S.multiply, a, integers(rng, a.shape, -2, 5))
        for name in "partition", "rpartition":
            a, sep = operands(rng, kind, 2)
            if i % 4:
                sep = np.array(sep, copy=True)
                sep[sep == sep.dtype.type()] = "a" if kind == "U" else b"a"
            g.case(name, getattr(S, name), a, sep)

    for i in range(70):
        a, old, new = operands(rng, kind, 3)
        args = [integers(rng, a.shape, -1, 4)] if i % 2 else []
        g.case("replace", S.replace, a, old, new, *args)
        (a,) = operands(rng, kind, 1)
        bounds = []
        for _ in range(i % 4):
            low = 1 if len(bounds) == 2 and i % 8 < 4 else -8
            bound = integers(rng, a.shape, low, 9)
            if len(bounds) == 2:
                bound = np.where(np.equal(bound, 0), 2, bound)[()]
            bounds.append(None if rng.random() < 0.2 else bound)
        g.case("slice", S.slice, a, *bounds)

    for i in range(40):
        a, b = operands(rng, kind, 2)
        if i % 2:
            a, b = b, a
        g.case("add", S.add, a, b)
        for name in "equal not_equal less less_equal greater greater_equal".split():
            if i % 6 == len(name) % 6 or i < 12:
                g.case(name, getattr(S, name), a, b)

    for name in "upper lower swapcase capitalize title".split():
        for i in range(12):
            (a,) = operands(rng, kind, 1)
            g.case(name, getattr(S, name), a)
        if kind == "U":
            special_cases = np.array([
                "stra\xdfe", "\ufb03x", "\u0130i", "\u0149a", "\u03a3a\u03a3 a\u03a3.", "\u01c6o \u01c5",
                "it's o'NE\u2019s", "\u1e9e", "\u0390\u0345", "1a2B", "\U00010400\U00010428",
            ])
            for a in layouts(special_cases):
                g.case(name, getattr(S, name), a)

g.save()
