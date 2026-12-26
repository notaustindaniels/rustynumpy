"""`np.savetxt`: what it writes to strings, bytes and files, after `TestSaveTxt` in NumPy's
`test_io.py`."""

import io
import itertools

from golden import *
import numpy as np
import textio

g = Golden("core", "text_savetxt", duplicates="skip")


def save(x, kind="str", **kwargs):
    return g.case("savetxt", textio.savetxt, kind, x, **kwargs)


def partial(x, **kwargs):
    """Everything about an error, and what was written before it."""
    out = io.BytesIO()
    try:
        np.savetxt(out, x, **kwargs)
    except Exception as e:
        errors = []
        while e is not None:
            errors.append((type(e).__qualname__, textio.our_names(str(e))))
            e = e.__cause__
        return errors, out.getvalue()
    return [], out.getvalue()


# --- numbers and formats ------------------------------------------------------

rng = g.rng
for dt in ALL_NUMERIC + LONGLONGS + [np.dtype(">f8"), np.dtype(">i4"), np.dtype("g"), np.dtype("G")]:
    a = np.array([[1, 2, 100], [0, 1, 7]]).astype(dt)
    for x in (a, a[0], a[:, :1], a[:, ::2], a.T):
        save(x)
        for fmt in ("%d", "%.3f", "%5s", "%r", "%x", "%g", "%c", "%a", "%i|", "%%"):
            save(x, fmt=fmt)
            save(x, fmt=fmt, delimiter=",", kind="bytes")
    for fmt in ("%d", "%x", "%c", "%a", "%%"):
        g.case("partial", partial, a[0], fmt=fmt)
specials = np.array([[0.0, -0.0, np.inf], [-np.inf, np.nan, 1e300], [1e-320, 0.1, -2.5]])
complex_specials = np.empty((2, 2), complex)
complex_specials.real, complex_specials.imag = specials[:2, 1:], specials[1:, :2]
for fmt in ["%.18e", "%.0f", "%+.3e", "% g", "%08.3f", "%-9.2f|", "%#.0f", "%G", "%s", "%r", "%d", "%.40f", "%5.1f%%", "%F"]:
    save(specials, fmt=fmt)
    save(specials[0], fmt=fmt)
    save(complex_specials, fmt=fmt)
for dt in "efdFDgG":
    x = np.array([[1.1, -2.7], [3.14159265358979, 1e-7]]).astype(np.float16).astype(dt)
    for fmt in ["%.18e", "%s", "%r", "%.3g", "%d"]:
        save(x, fmt=fmt)
x = rng.standard_normal((20, 3)) * 10.0 ** rng.integers(-20, 20, (20, 3))
save(x)
save(x, fmt="%.17g", delimiter="\t")
save(x.astype("f4"))
save(x + 1j * x[::-1], fmt="%.6e", delimiter=",")
for fmt in ["%x", "%o", "%#x", "%X", "%u", "%c", "%5d", "%-5d|", "%05d", "%+d", "% d", "%ld", "%.3d", "%s", "%e"]:
    save(np.array([[1, 65, 300], [-3, 9, 2**40]]), fmt=fmt)
    save(np.array([[1, 65, 200]], "u1"), fmt=fmt)
for fmt in [["%02d", "%3.1f"], "%02d : %3.1f", "%02d", ["%d"], ["%d"] * 3, "%d%d%d", "", "plain", "%", "%d %", "%q", "%(a)s", "%*d",
            "%*d %d", "%.*f", "%d %% %d", "%%%d", [], ["x", "y"], ["%d%d", ""], "%5", ["%d", "%y"], "é%d€"]:
    for a in (np.array([[1, 2], [3, 4]]), np.array([[1.5, 2.5]]), np.array([[1 + 2j, 3 - 4j]]), np.array([1, 2])):
        save(a, fmt=fmt)
        save(a, fmt=fmt, delimiter=",")
        g.case("partial", partial, a, fmt=fmt, header="h")

# --- complex ------------------------------------------------------------------

z = np.array([[np.pi - 1j * np.e, 1 + 2j], [-1.5 - 0j, complex(0, -0.0)]])
for fmt in [" %+.3e", "  %+.3e" * 4, ["(%.3e%+.3ej)"] * 2, "%.3e", ["%.1f"] * 2, "%.1f %.1f", ["%.1f%.1f", "%.1f%.1fj"], "%d", "%s"]:
    save(z, fmt=fmt)
    save(z, fmt=fmt, delimiter=";")
    save(z[0], fmt=fmt)

# --- shapes, structures and text ----------------------------------------------

for x in [np.array(1), np.array([[[1], [2]]]), np.zeros((0,)), np.zeros((0, 3)), np.zeros((3, 0)), np.zeros((2, 1)), np.array([1, 2])]:
    save(x)
    save(x, fmt="%d", header="a\nb", footer="c")
s = np.array([(1, 2, 3.5), (3, 4, -1.0)], dtype=[("foo", "i4"), ("bar", "i8"), ("baz", "f8")])
for x in [s, s[["foo", "baz"]], s[:1], s.reshape(1, 2), s[:0], np.array([(1,)], dtype=[("a", "i4")]),
          np.array([("ab", b"cd"), ("é", b"x")], dtype=[("u", "U3"), ("s", "S2")]),
          np.array([(1 + 2j, 3)], dtype=[("c", "c16"), ("d", "i2")]),
          np.array([(1, [1.5, 2])], dtype=[("a", "i4"), ("b", "f8", (2,))]),
          np.array([(1, [2], [[1], [2]])], dtype=[("a", "i4"), ("b", "i8", (1,)), ("c", "f8", (2, 1))]),
          np.array([(1, (2, 3))], dtype=[("a", "i4"), ("b", [("c", "i4"), ("d", "f4")])])]:
    for fmt in ["%d", "%s", "%.18e", ["%d", "%s"], "%r", "%x", "%c"]:
        save(x, fmt=fmt)
        save(x, fmt=fmt, delimiter=",", newline=";\n", kind="bytes")
        g.case("partial", partial, x, fmt=fmt)
for x in [np.array(["ab", "é", "\u03d6"]), np.array([b"ab", b"\xff'"]), np.array([["a", "b"], ["", "c"]]), np.array(["x\0y", "\U0001f600"]),
          np.array(["\ud800"])]:
    for fmt in ["%s", "%r", "%5s", "%.1s", "%d", "%a", "%c", ["%s"], "%.18e"]:
        # Strings of Rust have no surrogates.
        if x.tolist() != ["\ud800"]:
            save(x, fmt=fmt)
        for encoding in (None, "UTF-8", "ascii", "latin1", "utf-16", "utf-8-sig", "nope"):
            g.case("partial", partial, x, fmt=fmt, encoding=encoding)
for x in (np.array([True, False]), np.array([b"1"], "V3"), np.array([b"abc"], "V3")):
    for fmt in ("%d", "%s", "%.18e", "%r"):
        save(x, fmt=fmt)

# --- header and footer, encodings ---------------------------------------------

a = np.array([(1, 2), (3, 4)])
for header, footer, comments, newline in itertools.product(
    ("", "Test header / footer", "a\nb\n", "é"), ("", "c\n\nd", "\u20ac"), ("# ", "", "%é"), ("\n", "\r\n", "", "\u2028")
):
    save(a, fmt="%1d", header=header, footer=footer, comments=comments, newline=newline)
    for kind, encoding in [("bytes", None), ("bytes", "utf-8"), ("path", None), ("path", "utf-16"), ("gz", "latin1"),
                           ("path", "ascii"), ("path", "utf-8-sig"), ("bytes", "utf-16")]:
        save(a, kind=kind, encoding=encoding, fmt="%1d", header=header, footer=footer, comments=comments, newline=newline)
save(a, kind="path", encoding="nope")
save(a, kind="bytes", encoding="nope")
save(a, kind="str", encoding="nope")
for kind in ("bytes", "path", "gz"):
    save(np.arange(3000.0).reshape(-1, 3), kind=kind)

g.save()
