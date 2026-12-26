"""Golden cases for the functions of numpy.strings that call methods of str and bytes:
mod, encode, decode, translate."""

from golden import *  # must come before numpy
import encodings
import encodings.aliases
import importlib
import pkgutil
import sys

import numpy as np

from string_arrays import *

g = Golden("core", "strings_methods", duplicates="skip")
rng = g.rng
S = np.strings

# --- mod: every conversion with every kind of scalar -------------------------

VALUES = [
    np.array([0, -5, 127], "i1"),
    np.array([0, 65, 255], "u1"),
    np.array([97, -(2**15), 2**15 - 1], "i2"),
    np.array([97, 233, 2**16 - 1], "u2"),
    np.array([97, -(2**31), 0x1F600], ">i4"),
    np.array([97, 2**32 - 1], "u4"),
    np.array([0, 48, -(2**63), 2**63 - 1]),
    np.array([48, 2**64 - 1, 2**63], "u8"),
    np.array([2**64 - 1025], "u8"),
    np.array([1, 2], "q"),
    np.array([True, False]),
    np.array([0.1, -2.5, 65504, 6e-8], "f2"),
    np.array([0.1, -2.5, 3e38, 1e-45], "f4"),
    np.array([0.0, -0.0, 0.1, 2.5, 3.5, -1e16, 123456789.125, 1e300, 5e-324]),
    np.array([1.5, 0.1], ">f8"),
    np.array([1.5, -0.25], "g"),
    np.array([np.nan]),
    np.array([np.inf]),
    np.array([-np.inf], "f4"),
    np.array([np.nan], "g"),
    np.array([np.inf], "g"),
    np.array([1 + 2j, -0.5j], "F"),
    np.array([1.25 - 2j]),
    np.array([complex(np.nan, 1)]),
    np.array([complex(np.inf, 1)], "F"),
    np.array(["a", "\xe9", "\u4e2d", "'"]),
    np.array(["ab ", "a'\"\\b", "\n\x7f\u2028", "\xdf\U0001f600"]),
    np.array([""]),
    np.array(["1.5"]),
    np.array(["\ud800x"], ">U2"),
    np.array([b"a", b"\xff", b"'"]),
    np.array([b"ab ", b"a'\"\\", b"\n\x7f\x80"]),
    np.array([b""]),
    np.array([b"12", b" 7"], "V2"),
    np.array([b"ab", b"1."], "V2"),
    np.array([b"1_0"], "V3"),
]
CONVERSIONS = "diouxXeEfFgGcrsab%yS\xe9n"
FORMATS = ["%{}", "<%+08.3{}>", "%-12.2{}|", "% 6{}", "%#.0{}", "%#x{}"[:2] + "{}"]


def formats(kind, values):
    if kind == "U":
        yield from (f.format(c) for f in FORMATS for c in CONVERSIONS)
    else:
        yield from (f.format(c).encode("latin-1") for f in FORMATS for c in CONVERSIONS)


for kind in "US":
    for k, values in enumerate(VALUES):
        for i, text in enumerate(formats(kind, values)):
            if kind == "S" and values.dtype.char == "g" and text[-1:] in b"sb":
                continue  # shows the memory of a longdouble, which is another one in the port
            # The plain conversions with everything, the others with some.
            if i < len(CONVERSIONS) or (i + k) % 7 == 0:
                g.case("mod", S.mod, np.array(text), values)

SYNTAX = """x %% abc%dz %d%d %5%d %ld %hd %Ld %lld %.5 % %l %-+#0ld %(a)d %(a) %(a %((a)b)d %*d %.*d %d%*d
%99999999999999999999d %.99999999999d %.2147483648f %3000000000y %.d %.s %05s %-05d %+s %+d|%%|%%
%0-5d %z %dabc%""".split(" ")
for text in SYNTAX + ["%d %", "a%5\0d", "%\0", "%d\0", "%\u4e2d", "%5\u0663d"]:
    for value in [np.array([7]), np.array(["ab"]), np.array([b"ab"]), np.array([1.5]),
                  np.array([b"ab"], "V2"), np.array([5], "M8[D]"), np.array([5], "m8[s]")]:
        g.case("mod", S.mod, np.array([text]), value)
        if text.isascii():
            g.case("mod", S.mod, np.array([text.encode()]), value)

NAT = -(2**63)
TIMES = [
    np.array([0, 20000, -(2**62), NAT]).view("M8[D]"),
    np.array([0, 9999999999, -1]).view("M8[s]"),
    np.array([-1970, 3]).view("M8[Y]"),
    np.array([12, -(2**40)]).view("M8[M]"),
    np.array([0, 1234567]).view("M8[us]").astype(">M8[us]"),
    np.array([5, 10**15]).view("M8[ns]"),
    np.array([5]).view("M8[25s]"),
    np.array([5, NAT]).view("M8"),
    np.array([0, 90061, -1]).view("m8[s]"),
    np.array([3, 2**62]).view("m8[D]"),
    np.array([3]).view("m8[Y]"),
    np.array([3, NAT]).view("m8[ns]"),
    np.array([3]).view("m8"),
]


def one(v, dtype):
    out = np.empty(1, dtype)
    out[0] = v
    return out


for value in TIMES:
    for v in value.astype(value.dtype.newbyteorder("=")):
        v = one(v, value.dtype)
        for c in "sradxfc":
            g.case("mod", S.mod, np.array([f"%{c}"]), v)
        g.case("mod", S.mod, np.array([b"%s"]), v)
        g.case("mod", S.mod, np.array([b"%d %%"]), v)
        g.case("mod", S.mod, np.array([b"%g"]), v)

RECORDS = np.array([(1, 2.5), (-3, 0.1)], [("a", "i4"), ("b", "f8")])
for text in ["%s", "%r", "%(a)d", "%(a)5d|%(b).3f", "%(c)d", "%d", "%f", "%x", "%c", "abc", "%(a)d%d"]:
    g.case("mod", S.mod, np.array([text]), RECORDS)

for i in range(60):
    kind = "US"[i % 2]
    texts = ["%d", "a%5.1fb", "%s", "%-4d|", "%r", "%e", "%x"][: 3 + i % 5]
    a = rng.choice(np.array(texts, dtype="U"), SHAPES[rng.integers(len(SHAPES))]).astype(kind)
    dtype = "blfe?"[i % 5]
    value = sample(dtype, a.shape[rng.integers(0, a.ndim + 1) :], rng)
    if "x" not in "".join(texts) or dtype in "bl":
        g.case("mod", S.mod, laid_out(rng, np.asarray(a)), laid_out(rng, value))
g.case("mod", S.mod, "%d", 5)
g.case("mod", S.mod, b"%.2f", 2.5)
g.case("mod", S.mod, ["%d", "x%s"], [1, 2])
g.case("mod", S.mod, np.array([], "U3"), np.array([], "i4"))
g.case("mod", S.mod, np.array([1]), 1)
g.case("mod", S.mod, np.array(["%d", "%d"]), np.arange(3))

# --- encode and decode ----------------------------------------------------------

ENCODINGS = [
    "utf-8", "ascii", "latin-1", "utf-16", "utf-32", "utf-16-le", "utf-16-be", "utf-32-le",
    "utf-32-be", "utf-8-sig",
]
ERRORS = ["strict", "ignore", "replace", "backslashreplace", "surrogateescape", "surrogatepass",
          "xmlcharrefreplace", "foo"]
TEXTS = [
    "", "abc", "a\xe9", "\xe9\u0101b", "\u4e2d", "a\U0001f600", "\ud800", "\udc80a", "a\udcff\xe9",
    "\udce9\udce9b", "\ud83d\ude00", "a\0b", "\x7f\x80", "\xff\u0100", "\udc80\ud800",
    "\ufeffa", "\udcff\u20ac\udc80",
]  # fmt: skip
for text in TEXTS:
    g.case("encode", S.encode, np.array(text))
    for encoding in ENCODINGS:
        for errors in ERRORS:
            if errors in ("strict", "surrogateescape") or rng.random() < 0.6:
                g.case("encode", S.encode, np.array(text), encoding, errors)
for text in ["\udc80\ud800", "\ud800"]:
    g.case("encode", S.encode, np.array(text), "ascii", "namereplace")

DATA = [
    b"", b"abc", b"a\xe9", b"\xc3\xa9", b"\xe2\x82", b"\xe2\x82\xac", b"\xe2\x28\xa1", b"\xf0\x9f\x98\x80",
    b"\xf0\x9f\x98", b"\xf5a", b"\xed\xa0\x80", b"\xed\xb2\x80a", b"\xc0\x80", b"\x80\xbf", b"\xf4\x90\x80\x80",
    b"\xff\xfea\0", b"\xfe\xff\0a", b"\xff\xfe\0\0a\0\0\0", b"\0\0\xfe\xff\0\0\0a", b"\x3d\xd8\0\xde",
    b"\xd8\x3d\xde\x00", b"\0\xd8a\0", b"\0\xdca\0", b"a\0\0\xd8", b"a\0b\0c", b"a\0\0\0b", b"\0\0\x11\0",
    b"\xff\xff\xff\xffa\0\0\0", b"\0\xdc\0\0a\0\0\0", b"\0\0\0a\0\x11\0\0", b"\xef\xbb\xbfa", b"\xef\xbb\xbf",
    b"\0a\xd8a0", b"a\0a\xd80",    b"\xef\xbb", b"\xe0\x80\x80", b"\xf1\x80\x80a", b"a\xffb\xfe\xfd",
]  # fmt: skip
for data in DATA:
    g.case("decode", S.decode, np.array(data))
    for encoding in ENCODINGS:
        for errors in ERRORS + ["namereplace"]:
            if errors in ("strict", "surrogateescape", "replace") or rng.random() < 0.4:
                g.case("decode", S.decode, np.array(data), encoding, errors)

NAMES = [
    "UTF8", "utf_8", "Utf 8", "u8", "utf--8", ".utf8", "utf.8", "iso.8859.1", "ISO-8859-1", "L1", "us-ascii",
    "646", "hex", "HEX-Codec", "base-64", "rot13", "nope", "", " utf8 ", "x\u20ac", "utf\u20ac8", "8859", "zip",
    "utf-16le", "UTF-32BE", "u16", "a\0", "utf_8_sig", "UTF-8-SIG", "utf\xe98", "cp65001",
]  # fmt: skip
for name in NAMES:
    g.case("encode", S.encode, np.array(["ab\xe9"]), np.array([name]))
    g.case("decode", S.decode, np.array([b"ab\xe9\0"]), np.array([name]))
    g.case("encode", S.encode, np.array([""]), np.array([name]))
    g.case("decode", S.decode, np.array([b""]), np.array([name]))
# Encodings with a table: every byte, every character, and every name.
for module in pkgutil.iter_modules(encodings.__path__):
    if module.name in ("mbcs", "oem"):  # only on Windows
        continue
    if not hasattr(importlib.import_module("encodings." + module.name), "decoding_table"):
        continue
    every = bytes(range(256))
    text = every.decode(module.name, "ignore")
    g.case("decode", S.decode, np.array(every), module.name, "replace")
    g.case("encode", S.encode, np.array(text), module.name)
    g.case("encode", S.encode, np.array(text + "\ufffe\ua000"), module.name, "backslashreplace")
tables = []
for alias, name in encodings.aliases.aliases.items():
    if hasattr(sys.modules.get("encodings." + name), "decoding_table"):
        tables += [alias, alias.replace("_", ".").upper()]
g.case("encode", S.encode, np.array("a\xe9\u20ac"), np.array(tables), "replace")
for name in "cp.1252", "iso8859.2", "ISO 8859 2", "mac-roman", "mac.roman", "windows.1252", "cp-1252":
    g.case("encode", S.encode, np.array("a"), name)
for encoding in ["cp037", "cp1252", "ISO-8859-7", "macroman", "cp875"]:
    for errors in ERRORS:
        for text in TEXTS:
            g.case("encode", S.encode, np.array(text), encoding, errors)
        for data in [b"\x81\x8d\xae\xff", b"\xec\xe1ab", b"\xd2\xff\0b"]:
            g.case("decode", S.decode, np.array(data), encoding, errors)

for encoding in ["unicode_escape", "raw-unicode-escape"]:
    for text in TEXTS + ["\t\n\r\0\x1f\\'\"\x7f\x80\xff\u0100\uffff\U0010ffff", "\\u0041"]:
        g.case("encode", S.encode, np.array(text), encoding)
        g.case("encode", S.encode, np.array(text), encoding, "foo")
    for data in [
        rb"\d", rb"\400", rb"\777\d", rb"a\q\w", rb"\8", b"\\\xe9", rb"\u12", rb"\u12z", rb"\x1", rb"\x", rb"\N",
        rb"\U00110000", rb"\U0010ffff", rb"\U0011", b"ab\\", rb"\N{}", rb"\N{ab", rb"\ud800\udc00", rb"\Nab", rb"\u",
        b"\\\n\\'\\\"\\a\\v\\q", rb"\x1\u20\x4", rb"\\u0041\\\u0041", b"\\u00e9\\U0001f600\xff", rb"\q\x",
        rb"\a\b\t\n\v\f\r\1\12\123\1234\08\0", rb"\xaB\uFffe", b"\\", b"\xff\x80", b"\\u123\\", rb"\U00zz", b"a\\\\",
        rb"\d\400", rb"\400\500", b"\\\0a",
    ]:  # fmt: skip
        for errors in ERRORS:
            g.case("decode", S.decode, np.array(data), encoding, errors)
for name, method, a in [("encode", S.encode, np.array(["ab", "\xe9"])),
                        ("decode", S.decode, np.array([b"ab", b"\xe9"]))]:
    g.case(name, method, a, None, "foo")
    g.case(name, method, a, None, "ignore")
    g.case(name, method, a, ["latin-1", "ascii"], "replace")
    g.case(name, method, a, ["latin-1", "ascii"], [["replace"], ["ignore"]])
    g.case(name, method, a, 5)
    g.case(name, method, a, "ascii", 5)
    g.case(name, method, a, b"ascii")
    g.case(name, method, a, "ascii", np.array(["strict", "x\0y"]))
    g.case(name, method, a, ["a", "b", "c"])
    g.case(name, method, a[:0])
    g.case(name, method, a[:1].astype("U" if name == "decode" else "S"))
    g.case(name, method, np.array([1]))
    g.case(name, method, "ab" if name == "encode" else b"ab")
for i in range(20):
    for kind, name in ("U", "encode"), ("S", "decode"):
        (a,) = operands(rng, kind, 1)
        g.case(name, getattr(S, name), a, "latin-1", "ignore")
        g.case(name, getattr(S, name), a, errors="replace", encoding="utf-8")

# --- translate ------------------------------------------------------------------

UPPER = bytes(range(256)).upper()
SHIFT = bytes((i + 1) % 256 for i in range(256))
for i in range(30):
    (a,) = operands(rng, "S", 1)
    table = [UPPER, SHIFT, None, np.array([UPPER, SHIFT], "S256")[:, None]][i % 4]
    if i % 4 == 3 and a.ndim > 1:
        table = table[0]
    args = [[], [b"a"], [np.array([b"ab\x80"])], ["a"]][i % 4 if table is None else i // 4 % 4]
    g.case("translate", S.translate, a, table, *args)
    (a,) = operands(rng, "U", 1)
    table = ["", "\0" * 97 + "xy\0z", b"\0" * 97 + b"\xe9", np.array(["x" * 300, "y" * 34])[:, None], 5][i % 5]
    if i % 5 == 3 and a.ndim > 1:
        table = table[0]
    g.case("translate", S.translate, a, table)
a = np.array([b"abc", b"a"])
for table in [b"ab", b"", "x" * 64, "x" * 65, np.arange(32), np.zeros((), "V256"), 1.5]:
    g.case("translate", S.translate, a, table)
    g.case("translate", S.translate, a, table, b"a")
g.case("translate", S.translate, a, None, 97)
g.case("translate", S.translate, a, None, ["a", "b"])
g.case("translate", S.translate, a, None, ["a", "b", "c"])
g.case("translate", S.translate, a[:0], None)
u = np.array(["abc", "a\xe9"])
for table in ["", b"", 1.5, True, None, np.zeros((), "V8")]:
    g.case("translate", S.translate, u, table)
    g.case("translate", S.translate, u, table, "a")
g.case("translate", S.translate, np.array([""]), None)
g.case("translate", S.translate, u[:0], None)
g.case("translate", S.translate, np.array([1]), "a")
g.case("translate", S.translate, u, np.array(["a", "b", "c"]))


def translate_map(a, pairs):
    return S.translate(a, np.array(dict(pairs), object))


for a in layouts(np.array([["abc", "a\xe9"], ["", "xyz"]])):
    for pairs in [[[97, 98]], [[97, "xyz"], [98, None]], [[233, ""], [120, 0x4E2D]], []]:
        g.case("translate_map", translate_map, a, pairs)

g.save()
