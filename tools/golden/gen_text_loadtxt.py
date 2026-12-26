"""`np.loadtxt`: files as strings with options, mostly after NumPy's `test_loadtxt.py` and
`TestLoadTxt` in `test_io.py`."""

import itertools

from golden import *
import numpy as np
import textio

g = Golden("core", "text_loadtxt", duplicates="skip")
INTS = "bBhHiIlLqQ"
FLOATS = "efd"


def load(source, **kwargs):
    if isinstance(source, str):
        source = ("str", source)
    return g.case("loadtxt", textio.loadtxt, source, **kwargs)


def fits(field, char):
    """Is the long double also a double, which is what the port has?"""
    try:
        v = np.loadtxt([field], dtype=char, delimiter=";" if char == "g" else ",")
        with np.errstate(all="ignore"):
            return np.array_equal(v.astype(char.replace("g", "d").replace("G", "D")), v, equal_nan=True)
    except Exception:
        return True


def cause(source, **kwargs):
    """The message of an exception and of those that caused it."""
    out = []
    try:
        textio.loadtxt(source, **kwargs)
    except Exception as e:
        while e is not None:
            out.append((type(e).__qualname__, textio.our_names(str(e))))
            e = e.__cause__
    return out


def dt(*args, **kwargs):
    return np.dtype(*args, **kwargs)


# --- numbers ------------------------------------------------------------------

load("1.0e-1,2.0E1,3.0\n4.0e-2,5.0E-1,6.0\n7.0e-3,8.0E1,9.0\n0.0e-4,1.0E-1,2.0", delimiter=",")
load("\n".join(["0.9999999999999999", "9876543210.123456", "5.43215432154321e+300", "0.901", "0.333"]))
FIELDS = """0 1 +2 -3 007 -0 127 128 -128 -129 255 256 32767 32768 -32768 -32769 65535 65536
    2147483647 2147483648 -2147483648 -2147483649 4294967295 4294967296 9223372036854775807
    9223372036854775808 -9223372036854775808 -9223372036854775809 18446744073709551615
    18446744073709551616 99999999999999999999999 9223372043271415339
    1.0 2.1 .5 5. . +.5e3 1e 1e5 1E+5 1e-5 1e400 -1e400 1e-400 1e-320 65504 65520 1e39 -3.4e38
    1_1 0x10 1.5.2 1,5 abc inf -inf +inf Inf INFINITY infinit nan NaN -nan nan(1) NAN True False
    ++2 +-2 --2 -+2 + - e5 1- 1.0f 1d5 ١ ٢.٥ ½ é 日本
    0.1 0.30000000000000004 123456789012345678901234567890 4.9e-324 2.2250738585072014e-308
    1.7976931348623157e308 1.7976931348623159e308 9007199254740993 3.14159265358979323846""".split()
FIELDS += ["1\0", "\0", "1\x002", " 1 ", "\u20031\u2003", "1 2", "1\x1c", "\x1f2.5", "- 1", "1\x85"]
for char in INTS + "?" + FLOATS + "gFD":
    for field in FIELDS:
        if char != "g" or fits(field, char):
            load(("lines", [field]), dtype=dt(char), delimiter=";")
COMPLEX = """1 1.5 1j j -j +j 1+2j 1-2j 1+-2j 1--2j 1++2j 1-+2j (1+2j) (1) (2j) ((1)) (1+2j 1+2j) (1j (1
    1+2 1+j 1-j 1+2i 1+2J 1e5+2e5j 1e5j inf+infj nan+nanj nanj infj -infj inf-nanj 1+2j3 ()
    1.0-2.5j -19e2j (-19e2j) (7+-5.0j) 1+-+3 2.0+-1.5e00j""".split()
COMPLEX += [" 1 ", "( 1 )", " ( 4+5j ) ", "(  9j  )", "1 +2j", "1+ 2j", "1+2 j", "1\0", "\u202f2+3j\u202f", ""]
for char in "FDG":
    for field in COMPLEX:
        if char != "G" or fits(field, char):
            load(("lines", ["1," + field]), dtype=dt(char), delimiter=",")
for order in "<>":
    for char in INTS[:8] + FLOATS + "FD":
        load("1 2\n3 100", dtype=dt(char).newbyteorder(order))
load("1, 0\n10, -1\n0,0", dtype=bool, delimiter=",")
for char in INTS + "?" + FLOATS + "FD":
    load(' 3 ,"\u202f2\n"', dtype=dt(char), delimiter=",", quotechar='"')
line = " 1 , 2+3j , ( 4+5j ), ( 6+-7j )  , 8j , ( 9j ) \n"
for char in "FD":
    load(("lines", [line, line.replace(" ", "\u202f")]), dtype=dt(char), delimiter=",")
for char in FLOATS + "FD":
    load(("lines", ["0" * 1000 + ".123456789"]), dtype=dt(char))
load("9223372043271415339 9223372043271415853", dtype=np.uint64)
load("-9223372036854775807 9223372036854775807", dtype=np.int64)
rng = g.rng
for char in "efd":
    bits = {"e": "u2", "f": "u4", "d": "u8"}[char]
    values = rng.integers(0, np.iinfo(bits).max, 300, dtype=bits, endpoint=True).view(char)
    load(" ".join(repr(float(v)) for v in values), dtype=dt(char))
    load(" ".join("%.*e" % (i % 25, v) for i, v in enumerate(values)), dtype=dt(char))

# --- white space, delimiters, comments, quotes --------------------------------

for ws in [" ", "\t", "\u2003", "\xa0", "\u3000", "\x1c", "\x85"]:
    load(f"1 2{ws}30\n\n{ws}\n4 5 60{ws}\n  {ws}  \n7 8 {ws} 90\n  # comment\n3 2 1", dtype=int)
    load(f"1{ws}2{ws}3\n4{ws}5{ws}6\n", comments=ws)
    load(f"1{ws}2{ws}3\n4{ws}5{ws}6\n", quotechar=ws)
    load(f"1{ws}2{ws}3\n4{ws}5{ws}6\n", delimiter=ws)
load("1,2,30\n\n4,5,60\n\n7,8,90\n# comment\n3,2,1", dtype=int, delimiter=",")
load("1 \t2 \t3\tstart \n4\t5\t6\t  \n7\t8\t9.5\t", delimiter="\t",
     dtype=dt({"names": ("x", "y", "z", "comment"), "formats": ("<i4", "<i4", "<f4", "|S8")}))
for comments in ["#", "%", "//", "@-", "this is a comment:", None, ["#"], ["#", "%"], ["//", "%"],
                 [], "", ["#", ""], ["#", ","], [","], ",", ["##", "#"], "é", "\U0001f600"]:
    for text in ["# IGNORE\n1.5, 2.5# ABC\n3.0,4.0# XXX\n5.5,6.0\n", "1,2 % x # y\n3,4"]:
        text = text.replace("#", comments) if isinstance(comments, str) and comments else text
        load(text, delimiter=",", comments=comments)
        load(("lines", text.splitlines(True)), delimiter=",", comments=comments, quotechar='"')
load("# comment\n1,2,3\n@ comment2\n4,5,6 // comment3", dtype=int, delimiter=",",
     comments=["#", "@", "//"])
load(("bytes", b"/ 1\n1,2,3,5\n/* x\n"), dtype=int, delimiter=",", comments="/*")
load("*/ comment\n1,2,3,5\n", dtype=int, delimiter=",", comments="/*")
load("100,foo,200\n300,None,400", delimiter=",", comments=None,
     dtype=dt([("x", int), ("a", "S10"), ("y", int)]))
for delimiter in ["", ",,", "\n", "\r", ",", "é", "\u20ac", "\U0001f600", "\0", "1", "#"]:
    load(f"1{delimiter}2\n3{delimiter}4".replace("\n\n", "\n"), delimiter=delimiter)
    load("1 2 3", quotechar=delimiter)
    load("1 2 3", comments=delimiter)
load("1, 2, 3", delimiter=",", quotechar=",")
load("1 2 3", comments="#", quotechar="#")
load(("lines", ["1\0002\0003\n", "4\0005\0006"]), delimiter="\0")
quoted = dt([("f0", "U8"), ("f1", float)])
for q in "\"'`é":
    load(f"{q}alpha, x{q}, 2.5\n{q}beta, y{q}, 4.5\n{q}gamma, z{q}, 5.0\n", dtype=quoted,
         delimiter=",", quotechar=q)
    load(f"{q}alpha, x{q}     2.5\n{q}beta, y{q} 4.5\n{q}gamma, z{q}   5.0\n", dtype=quoted,
         quotechar=q)
lat = dt([("f0", "U24"), ("f1", float), ("f2", float)])
load('"lat,long", 45, 30\n', dtype=lat, delimiter=",")
load('"lat,long", 45, 30\n', dtype=lat, delimiter=",", quotechar='"')
for text in ['1\n\n"4"\n""', '1\n\n"4"\n"', '"Hello, my name is ""Monty""!"', '"a"b,c', '"a"b"c"', '""',
             '""""', '"""', 'a"b"', '"a\nb"', '"a\r\nb",c', '"a#b" # c', '"a" "b"', ' "a"', '"a" ,b',
             '"', '"a', '"a\n', '"""a"" b"', "'a'", '1,"2\n', '"1""2",3']:
    for delimiter in [",", None]:
        load(text, delimiter=delimiter, dtype=dt("U30"), quotechar='"')
        load(text, delimiter=delimiter, dtype=dt("U"), quotechar='"')
        load(("lines", text.splitlines(True)), delimiter=delimiter, dtype=dt("S9"), quotechar='"')
for data in [["1,2\n", "2\n,3\n"], ["1,2\n", "2\r,3\n"], ["1,2\n", "2,3\r\n"], ["1,2\n", "'2\n',3\n"],
             ["1,2\n", "'2\r',3\n"], ["1,2\n", "'2\r\n',3\n"], ["1,2", "3,4\n\n"], ["1,2\n5,6"],
             ["1,2\r", "3,4\r"], ["1,2\r\r\n"], ["", "1,2", ""], ["\n", "1,2"], [b"1,2", "3,4"],
             ["'1", "2',3"], ["1,2\n", "'2\n"]]:
    load(("lines", data), delimiter=",", quotechar="'")
    load(("gen", data), delimiter=",")
for newline in ["\n", "\r", "\r\n"]:
    data = [row.replace("\n", newline) for row in ['1,"2\n"\n', '3,"4\n', '1"\n']]
    load(("lines", data), dtype=dt("U5"), delimiter=",", quotechar='"')
    load(("path", f"1 21{newline}3 42{newline}".encode()))
    load(("path", f"1 21{newline}{newline}3 42".encode()), max_rows=1)
    load(("bytes", f"1 21{newline}3 42{newline}".encode()))
    load(f"1 21{newline}3 42{newline}")

# --- shapes, rows and columns -------------------------------------------------

TABLES = ["1 2 3 4 5\n", "1\n2\n3\n4\n5\n", "42", "1 2\n3 4", "", "\n\n\n", "# 1 2 3\n# 4 5 6\n"]
for text, ndmin, unpack in itertools.product(TABLES, (0, 1, 2), (False, True)):
    load(text, ndmin=ndmin, unpack=unpack)
    load(text, dtype=int, ndmin=ndmin, unpack=unpack, usecols=(0, 0))
for ndmin in (-1, 3, 10):
    load("1", ndmin=ndmin)
for text, usecols in itertools.product(TABLES[4:], [None, (1, 2, 3), (), 0]):
    for kind in ("str", "bytes", "lines"):
        data = {"str": text, "bytes": text.encode(), "lines": text.splitlines(True)}[kind]
        load((kind, data), usecols=usecols)
        load((kind, data), dtype=dt("S"), usecols=usecols)
        load((kind, data), dtype=dt("i4, f8"), ndmin=2)
for source in [("gen", []), ("lines", ["#'\\é"]), ("lines", [b"#\xff'"]), ("lines", ["#'\""])]:
    load(source)
    load(source, comments=["#", "%"])
for skiprows in range(5):
    load("1 2 3\n4 5 6", skiprows=skiprows)
    load("# comment\n1,2,3,5\n", dtype=int, delimiter=",", skiprows=skiprows)
    load("x\n\n1 2\n\n3 4\n", skiprows=skiprows)
    load(("path", b"x\n\n1 2\n\n3 4\n"), skiprows=skiprows)
    load('"1\n2" 3\n3 4\n', skiprows=skiprows, quotechar='"')
    for max_rows in (None, 0, 1, 2, 3, 6):
        load("c\n1,2,3,5\n4,5,7,8\n2,1,4,5", dtype=int, delimiter=",", skiprows=skiprows, max_rows=max_rows)
        load(("lines", ["-1,0", "1,2", "", "3,4"]), dtype=int, delimiter=",", skiprows=skiprows,
             max_rows=max_rows)
        load(("lines", ["-1,0\n", "1,2\n", "\n", "3,4\n"]), dtype=dt("U"), delimiter=",",
             skiprows=skiprows, max_rows=max_rows)
for param, value in itertools.product(("skiprows", "max_rows"), (-3, -1)):
    load("1", **{param: value})
USECOLS = [0, 1, -1, 5, -6, (1,), (0, -2), (2, 0), (0, 0, 1), [3], [], (0, 2**40), (-(2**60),)]
for usecols in USECOLS:
    load("0,0,9\n0,8,0,7\n0,6,5,0,4\n", delimiter=",", usecols=usecols)
    load("1 2 3\n4 5 6\n", usecols=usecols)
    load("1 x 3\n4 y 6\n", dtype=dt("U"), usecols=usecols)
    load("1 2 3\n4 5 6\n", usecols=usecols, dtype=dt("i4, i8"))
    load("1 2 3\n4 5 6\n", usecols=usecols, dtype=dt([]))
load("0,0,9\n0\n0,5,5,0,8\n", delimiter=",", usecols=[0, -2])
load("JOE 70.1 25.3\n                BOB 60.5 27.9\n                ", usecols=(0, 2),
     dtype=dt([("stid", "S4"), ("temp", "f8")]))
for rows in [["1,2,3", "1,2,3", "4,3,2,1"], ["1,2", "", "1"], ["1", "1,2"], ["#", "1,2", "#", "1,2,3"]]:
    load(("lines", rows), delimiter=",")
    load(("lines", rows), delimiter=",", dtype=dt("U"))
    load("\n".join(rows), delimiter=",", skiprows=1)
load("1 2 3\n4 5 6\n2 3")

# --- dtypes -------------------------------------------------------------------

mixed = "1000;2.4;alpha;-34\n2000;3.1;beta;29\n3500;9.9;gamma;120\n4090;8.1;delta;0\n5001;4.4;epsilon;-99\n"
mixed_dtype = dt([("f0", np.uint16), ("f1", float), ("f2", "S7"), ("f3", np.int8)])
for skiprows, unpack in itertools.product(range(4), (False, True)):
    load(mixed, dtype=mixed_dtype, delimiter=";", skiprows=skiprows, unpack=unpack)
load(mixed.replace("a", "'a").replace("a;", "a';"), dtype=mixed_dtype, delimiter=";", quotechar="'")
point = dt([("x", float), ("y", float)])
STRUCTURED = [
    (dt([("a", "u1", 2), ("b", "u1", 2)]), "0,1,2,3\n6,7,8,9\n"),
    (dt([("a", "u1", (2, 2))]), "0,1,2,3\n"),
    (dt([("code", int), ("points", point, (2,))]), "100,1,2,3,4\n200,5,6,7,8\n"),
    (dt("i1, i4, i1, i4, i1, i4", align=True), "1,2,3,4,5,6\n7,8,9,10,11,12\n"),
    (dt([("x", int), ("y", [("t", int), ("s", float)])]), "1,2,3.0\n4,5,6.0\n"),
    (dt([("name", "S4"), ("x", float), ("block", int, (2, 2, 3))]), "aaaa,1.0" + ",7" * 12),
    (dt([("a", "i4")]), "1\n2\n"),
    (dt("i,2i"), "1,1\n"),
    (dt([]), "1,2\n3,4,5"),
    (dt({"names": ["a", "b"], "formats": ["i4", "f8"], "offsets": [8, 0], "itemsize": 20}), "1,2\n3,4"),
    (dt("V5"), "abcde,fghijk,a"),
    (dt("(2,)f8"), "1,2\n3,4"),
    (dt("(2,2)i4"), "1,2,3,4\n5,6,7,8"),
]
for (dtype, text), kwargs in itertools.product(
    STRUCTURED, [{}, {"unpack": True}, {"ndmin": 2}, {"usecols": [0]}, {"usecols": [0, 1]}, {"max_rows": 0}]
):
    load(text, dtype=dtype, delimiter=",", **kwargs)
for text in ["M 21 72\nF 35 58", "M 21\nF 35", "M 21 x", "M x 21", "M 21 72 5"]:
    load(text, dtype=dt("S1, i4, f4"), unpack=True)
for dtype, value in [("i2", 1), ("u2", 1), ("i4", 0x10203), ("u8", 0x1020304050607), ("f2", 3.07e-05),
                     ("f4", 9.2557e-41), ("c8", 9.2557e-41 + 2.8622554e-29j), ("f8", -1.758571353180402e-24),
                     ("c16", 5.406409232372729e-29 - 1.758571353180402e-24j), ("U2", "\U00010203\U000a0b0c")]:
    for order in "<>":
        dtype = np.dtype(dtype).newbyteorder(order)
        load(("lines", [f"x,{value}\n"]), dtype=dt([("a", "S1"), ("b", dtype)]), delimiter=",", max_rows=1)
        load(("lines", [f"{value}\n"]), dtype=dtype)
STRINGS = ["AAA,5-1\nBBBBB,0-3\nC,4-9\n", "é,日本\n\U0001f600,x\n", "a\0,\0\n\0b,c\0d", ",\n,,\n", ",\n,\n"]
for text, code in itertools.product(STRINGS, ["S", "U", "S2", "U2", ">U3", "S0", "U0", ">U0", "V3", "V"]):
    load(text, dtype=dt(code), delimiter=",")
    load(text, dtype=dt(code), delimiter=",", max_rows=1, unpack=True)
for i in (1, 2, 7, 8, 9, 127, 128, 129, 1023):
    load(("lines", ["," * i]), delimiter=",", dtype=dt("S"), max_rows=10)
load(("lines", ["\u2013"]), dtype=dt("S5"))
load(("lines", ["ab\u2013"]), dtype=dt("S"))
load(("lines", ["\ud800x"]), dtype=dt("U"))
load(("lines", ["1", "\ud800x"]), dtype=float)
load(" ".join(["1.5 2.5"] * 6000) + "\n", dtype=np.float32)
load("\n".join(str(i % 7) for i in range(20000)), dtype=np.int8)
load("\n".join(f"{i} {i * 2}" for i in range(3000)), dtype=dt("i2, u4"))
load("\n".join(f"{i} {i * 2}" for i in range(3000)), dtype=dt("i2, u4"), max_rows=2999)
load("x" * 9000 + "," + "y" * 20000, dtype=dt("S3"), delimiter=",")

# --- converters ---------------------------------------------------------------

NAMES = [n for n in textio.CONVERTERS if n not in ("tuple",)]
for name, char in itertools.product(NAMES, ["d", "i", "?", "D", "S3", "U3", "S", "U", "e"]):
    for encoding in (None, "bytes"):
        load("15 2\n30 4", dtype=dt(char), converters=name, encoding=encoding)
for conv in [[(0, "or999")], [(-1, "or999")], [(3, "or999")], [(1, "hex")], [(5, "int")], [(-6, "int")], [],
             [(1, "minus1"), (-4, "half")], [(0, "is_bytes")], [(0, "no_x")]]:
    load("1,2,3,,5\n6,7,8,9,10\n", dtype=int, delimiter=",", converters=conv)
    load("1,2,3,,5\n6,7,8,9,10\n", dtype=int, delimiter=",", converters=conv, usecols=(1, 3))
    load("1,2,3,4,5\n6,7,8,x9,10\n", dtype=dt("i4, f8, i4, f8, S2"), delimiter=",", converters=conv,
         encoding="bytes")
load("0,1,2\n0,1,2,3,4", delimiter=",", usecols=[0, -1], converters=[(-1, "minus1")])
load("1 21\n3 42\n", usecols=(1,), converters=[(0, "hex")])
load("1 21\n3 42\n", usecols=(1,), converters=[(1, "hex")])
load("cat,dog\n\u03b1\u03b2\u03b3,\u03b4\nabc,def\n", dtype=dt("U12"), converters=[(0, "upper")], delimiter=",",
     encoding=None)
load("1.5,2.5,Abc\n3.0,4.0,dEf\n", dtype=dt([("m", "i4"), ("r", "f4"), ("code", "U8")]), delimiter=",",
     converters=[(0, "len"), (-1, "upper")])
load("abc,def\nrst,xyz", dtype=dt("U3"), converters="upper", delimiter=",", encoding="bytes")
load("é,def\nrst,xyz", dtype=dt("U3"), converters="upper", delimiter=",", encoding="bytes")
load("\u20ac,def\nrst,xyz", dtype=dt("U3"), converters="upper", delimiter=",", encoding="bytes")
for conv in ("none", "list", "value_error", "type_error", "key_error", "big", "abc", "no_x"):
    for dtype in ("d", "i4", "U"):
        g.case("cause", cause, ("str", "1 2\n3 x"), dtype=dt(dtype), converters=conv)
        g.case("cause", cause, ("str", "1 2\n3 x"), dtype=dt(dtype), converters=[(1, conv)])
for char in INTS + FLOATS + "D?":
    g.case("cause", cause, ("str", "1 2\n3 x"), dtype=dt(char))
for conv in ("list", "tuple", "array", "array0", "none"):
    for char in ("?", "b", "Q", "e", "f", "d", "F", "D", "g", "G", "S3", "U3", "V3", "S", "U"):
        g.case("cause", cause, ("str", "1"), dtype=dt(char), converters=conv)
g.case("cause", cause, ("lines", ["a", "\u2013"]), dtype=dt("S5"))

def chunked(source, chunk_size, **kwargs):
    old = np.lib._npyio_impl._loadtxt_chunksize
    np.lib._npyio_impl._loadtxt_chunksize = chunk_size
    try:
        return textio.loadtxt(source, **kwargs)
    finally:
        np.lib._npyio_impl._loadtxt_chunksize = old


# --- chunks of rows -----------------------------------------------------------

for rows, size, max_rows in itertools.product((0, 1, 4, 5, 10, 11), (1, 5, 50000), (None, 0, 3, 5, 10, 20)):
    text = "\n".join(["ab c"] * rows + ["abcdef gh"])
    for char in "SU":
        g.case("chunked", chunked, ("str", text), size, dtype=dt(char), max_rows=max_rows, skiprows=1)


# --- encodings ----------------------------------------------------------------

TEXTS = ["1 é x", "5,6,7,Õscar\r\n15,2,3,hello\r\n", "a \u20ac\nb \U0001f600"]
for text, encoding in itertools.product(TEXTS, ["utf-8", "UTF-16", "latin1", "ascii", None, "bytes", "nope", "utf-32-be"]):
    codec = {None: "utf-8", "bytes": "utf-8", "nope": "utf-8"}.get(encoding, encoding)
    data = text.encode(codec, "replace")
    for kind, code in itertools.product(("bytes", "path", "gz"), "SU"):
        load((kind, data), dtype=dt(code), encoding=encoding)
load(("bytes", b"\xff 1"), dtype=dt("U"), encoding="utf-8")
load(("bytes", b"1 2\n\xff 1"), encoding="ascii")
load(("path", b"1 2\n3 \xff"), encoding="ascii")
load(("path", b"1 2\n3 \xff"))
load(("bytes", b"1 2\n3 \xff"))
load("1 é", dtype=dt("U"), encoding="nope")
load("1 2", encoding="nope")
load(("gen", [b"1 2", "3 4"]))
load(("bytes", b"\xef\xbb\xbf1 2"), encoding="utf-8-sig")
load(("path", b"\xef\xbb\xbf1 2"), encoding="utf-8-sig")
load(("path", b"\xef\xbb\xbf1 2"))
for data in [b"0 1 2\n3 4 5", b"0 1 2\r3 4 5\r", b"\n0 1 2\r\n3 4 5\r\n"]:
    load(("gz", data))
    load(("path", data), comments=["#", "%"])

g.save()
