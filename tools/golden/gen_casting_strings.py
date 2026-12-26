"""Golden files for casts between S, U and numbers (crates/core/tests/casting/strings.rs)."""

from golden import Golden

import numpy as np

from gen_casting_numeric import DTYPES, values

NUMBERS = """
0 1 -1 +7 127 128 -128 -129 255 256 32767 32768 65535 65536 2147483647 2147483648 4294967295
4294967296 9223372036854775807 9223372036854775808 -9223372036854775808 -9223372036854775809
18446744073709551615 18446744073709551616 99999999999999999999999 -99999999999999999999999
007 1_000 1__0 _1 1_ 0x10 0b1 1.5 -2.5 .5 5. 1e3 1E+3 1e 1e+ 1.5e-3 -0.0 0e0 . - + e5
inf -inf +Infinity infin nan -nan NaN nan(12) nan(a_b) nan( 1e400 -1e400 1e40 -1e40 3.4028235e38
3.4028236e38 65504 65519 65520 1e6 1e-400 1e-50 1e-8
1+2j 1-2j -1.5e3+0.5J 3j -j j +j (1+2j) (1+2j 1+2 1+j 1e400j 1+1e40j nan+infj 1_0j 1__0j 1j2
True False abc x1 1x 1.2.3 0x1.8p3 0X.8P-1 0x1p 0xg 0x1p99999 0x1.fffffffffffff8p3 1e5000 1e-5000
"""
TEXTS = NUMBERS.split() + [
    "", " ", "  12", "12  ", "\t1.5\n", " ( 1+2j ) ", "1 2", "\x0b\x0c7\r", "\x1c5", "1\x002", "\x001",
    "'", '"', "'\"", "a\\b\n", "1" * 40, "9" * 210 + "x", "1" * 4301, "0." + "3" * 60,
]
WIDE = ["\u0663", "\u0661\u0662.\u0665", "\xa07\u2003", "\xe9", "1\u20ac", "\U0001f600", "\ud800", "a\udc00\udc01",
        "\xe9\xe9a\xe9", "\x7f1", "\uff11", "\u30001", "\u200b1"]
RAW = [b"\xff", b"1\xff", b"\xc3", b"\xc3a", b"1\xe2\x82", b"1\xe2\x82a", b"\xf0\x9f\x98", b"\xf0\x9fa", b"\xed\xa0\x80",
       b"\xc0\x80", b"\xf5a", b"\xf4\x90\x80\x80", b"\xd9\xa3", b"\xa01", b"1\x85", b"\x1c1", b"\x7f"]
# Numbers that only a long double wider than a double can hold.
BEYOND_DOUBLE = ["1e400", "-1e400", "1e-400", "1e400j", "1" * 4301]
BEYOND_DOUBLE += [s.encode() for s in BEYOND_DOUBLE]
TARGETS = ["?", "i1", "u1", "i2", "u2", "i4", "u4", "l", "L", "q", "Q", "f2", "f4", "f8", "g", "c8", "c16", "G"]


def astype(src, dtype):
    return src.astype(dtype)


def narrowed(src, dtype):
    """Results that JSON has no room for, as doubles."""
    dtype = np.dtype(dtype)
    out = src.astype(dtype)
    with np.errstate(all="ignore"):
        return out.astype("c16" if dtype.kind == "c" else "f8")


def raising(src, dtype):
    with np.errstate(all="raise"):
        return src.astype(dtype)


def system_error(src, dtype):
    """The message, or None if the conversion works. Golden files record no SystemError."""
    try:
        src.astype(dtype)
    except SystemError as e:
        return str(e)


def copyto(dst, src):
    np.copyto(dst, src, casting="unsafe")


def main():
    g = Golden("core", "casting_strings", duplicates="skip")

    # Text of numbers.
    for a in DTYPES:
        x = values(a)
        extra = [0.1, 1 / 3, 1e-4, 9.999e-5, 1e15, 1e16, 123456.7, 999999.0, 1e6, 1e22, 999.5, 1000.0, 2.5e-7]
        if a.kind in "fc" and a.char not in "gG":
            with np.errstate(all="ignore"):
                y = np.array(extra + [-v for v in extra], a)
                if a.kind == "c":
                    y = np.concatenate([y, 1j * y, y + 1j * y[::-1]])
            x = np.concatenate([x, y])
        if a.char in "gG":
            # Values that have the same digits as doubles.
            x = np.array([0, -0.0, 1, -1.5, 1024, 1e10, 1e15, 1e16, 3e20, 0.0625, np.inf, -np.inf, np.nan], a)
            if a.char == "G":
                y = np.zeros((3, len(x)), a)
                y.real[1:] = x.real, x.real[::-1]
                y.imag[:] = x.real, x.real, -x.real
                x = y.ravel()
        for t in ("S", "U", "S3", "U2", "S0", ">U40", "S70"):
            g.case("astype", astype, x, t)
        g.case("astype", astype, x[:5].astype(a.newbyteorder("S")), "U")
        g.case("astype", astype, x[::-3], "S")

    # Numbers from text, one by one: each may fail in its own way.
    def parse(text):
        src = np.array([text])
        for t in TARGETS:
            if t in "gG" and text in BEYOND_DOUBLE:
                continue
            g.case("narrowed" if t in "gG" else "astype", narrowed if t in "gG" else astype, src, t)

    for text in TEXTS:
        parse(text)
        parse(text.encode())
    for text in WIDE + RAW:
        parse(text)
    for text in "1e400", "1e40", "1e6", "1e-400", "1e-50", "1e-7", "1e40j", "1", "x":
        for t in "f2", "f4", "f8", "c8", "c16", "i4":
            g.case("raising", raising, np.array([text]), t)

    # Several elements, layouts and byte orders.
    many = np.array(["1", "-20", "", "300", "0"])
    for src in many, many.astype("S"), many.astype(">U5"):
        for t in ("?", ">i2", "<f8"):
            good = src[[0, 1, 3, 4]]
            g.case("astype", astype, good, t)
            g.case("astype", astype, good[::-2], t)
        g.case("astype", astype, src, "i2")
        g.case("astype", astype, src, "?")
    odd = np.zeros(4, [("pad", "u1"), ("a", "U3"), ("b", ">c8"), ("c", "S5")])["a"]
    odd[...] = ["1", "2j", "3+4", "5+6j"][0]
    g.case("astype", astype, odd, ">c8")

    # Text to text.
    text = np.array(["", "a", "abc", "ab\0c", "\0x", "abcdefgh"])
    for src in text, text.astype("S"), text.astype(">U8"):
        for t in ("S", "U", "S3", "U3", ">U3", "S8", "U8", ">U8", "S11", "U11", ">U11", "S0", "U0"):
            g.case("astype", astype, src, t)
            g.case("astype", astype, src[::-2], t)
    for t in WIDE + RAW:
        src = np.array([t, t[:1]])
        for to in "S", "S1", "U", "U1", ">U2":
            g.case("astype", astype, src, to)
        if src.dtype.kind == "U":
            g.case("astype", astype, src.astype(src.dtype.newbyteorder()), "U3")
            g.case("astype", astype, src.astype(src.dtype.newbyteorder()), "S1")
    bad = np.array([0x41, 0x110000], "u4").view("U1")
    for t in "S", "S1", "i4", "?", "U2", ">U1", "c8":
        g.case("system_error", system_error, bad[1:], t)
    # An error leaves the elements after it alone.
    for src in (["ab", "\xe9", "c"], [b"ab", b"\xff", b"c"], ["1", "x", "3"], [b"4", b"5", b""]):
        for t in ("U4", "S4", "i4", "f8"):
            g.case("copyto", copyto, np.full(3, 9).astype(t), np.array(src), mutates=0)
    g.save()


if __name__ == "__main__":
    main()
