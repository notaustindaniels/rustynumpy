"""`np.genfromtxt`: files as strings with options, mostly after `TestFromTxt` in NumPy's
`test_io.py`. Dictionaries among the options are recorded as lists of pairs."""

import itertools

from golden import *
import numpy as np
import textio

g = Golden("core", "text_genfromtxt", duplicates="skip")
objects = Golden("core", "text_genfromtxt_objects", duplicates="skip")


def load(source, **kwargs):
    if isinstance(source, str):
        source = ("str", source)
    is_object = textio.gives_objects(textio.genfromtxt, source, **kwargs)
    return (objects if is_object else g).case("genfromtxt", textio.genfromtxt, source, **kwargs)


def both(source, **kwargs):
    load(source, **kwargs)
    load(source, usemask=True, **kwargs)


def dt(*args, **kwargs):
    return np.dtype(*args, **kwargs)


BYTES = {"dtype": None, "encoding": "bytes"}

# --- basics -------------------------------------------------------------------

both("1 2\n3 4", dtype=dt([("x", "i4"), ("y", "i4")]))
both("M 64.0 75.0\nF 25.0 60.0", dtype=dt({"names": ("g", "a", "w"), "formats": ("S1", "i4", "f4")}))
for char in "?bBhHiIlLqQefdFDSUg":
    for text in ["1 2\n3 4", "1\n2\n3\n4\n", "1,2,3,4\n", "7", "1 x\n 2.5 3", "-1 300\nTrue false", ""]:
        both(text, dtype=dt(char))
        both(text, dtype=dt(char), delimiter=",")
both("1,2,3,5\n", dtype=int, delimiter=",", comments="#")
for text in ["# comment\n1,2,3,5\n", "1,2,3,5# comment\n", "comment\n1,2,3,5\n", "1,2#\n#\n#,\n3,4"]:
    for skip_header, comments in itertools.product((0, 1, 2, 9, -1), ("#", None, "c", "", "//")):
        load(text, dtype=int, delimiter=",", skip_header=skip_header, comments=comments)
for text, ndmin, unpack in itertools.product(
    ["1 2 3 4 5\n", "1\n2\n3\n4\n5\n", "42", "1 2\n3 4", ""], (0, 1, 2), (False, True)
):
    both(text, ndmin=ndmin, unpack=unpack)
    both(text, dtype=dt([("a", "i4")]), ndmin=ndmin, unpack=unpack)
    both(text, dtype=dt([("a", "i4"), ("b", "f8")]), ndmin=ndmin, unpack=unpack)
    both(text, dtype=None, ndmin=ndmin, unpack=unpack)
for ndmin in (-1, 3):
    load("1", ndmin=ndmin)

# --- footer and invalid lines -------------------------------------------------

data = [f"# {i}" for i in range(1, 6)] + ["A, B, C"] + [f"{i},{i:3.1f},{i:03d}" for i in range(51)]
data[-1] = "99,99"
for footer in (0, 1, 10, 60):
    both("\n".join(data), delimiter=",", names=True, skip_header=5, skip_footer=footer)
    load("\n".join(data), delimiter=",", names=True, skip_header=5, skip_footer=footer, invalid_raise=False)
BASES = ["1 1\n2 2\n3 3\n4 4\n5  \n6  \n7  \n", "1 1\n2  \n3 3\n4 4\n5  \n6 6\n7 7\n", "1\n1 2\n1 2\n", "1 2\n\n3\n"]
for text, footer, invalid_raise in itertools.product(BASES, (-1, 0, 1, 2, 3, 4, 7, 9), (True, False)):
    both(text, skip_footer=footer, invalid_raise=invalid_raise)
    load(text, skip_footer=footer, invalid_raise=invalid_raise, skip_header=1, dtype=None)
    load(text, skip_footer=footer, invalid_raise=invalid_raise, usecols=(0, 1))
rows = ["a, b, c, d, e"] + (["2, 2, 2, 2 2"] + ["1, 1, 1, 1, 1"] * 9) * 5
for invalid_raise, usecols, dtype in itertools.product((True, False), (None, (0, 4), (0, 1), (-1,)), (None, float)):
    kwargs = {} if usecols is None else {"usecols": usecols}
    load("\n".join(rows), delimiter=",", names=True, invalid_raise=invalid_raise, dtype=dtype, **kwargs)
for max_rows in (-1, 0, 1, 2, 3, 4, 5, 9, None):
    for invalid_raise in (True, False):
        load("1 1\n2 2\n0 \n3 3\n4 4\n5  \n6  \n7  \n", max_rows=max_rows, invalid_raise=invalid_raise)
    load("a b\n#c d\n1 1\n2 2\n#0 \n3 3\n4 4\n5  5\n", skip_header=1, max_rows=max_rows, names=True)
    load("1 2\n", max_rows=max_rows, skip_footer=1)
    load("1 2\n", max_rows=max_rows, skip_footer=-1)

# --- detected dtypes ----------------------------------------------------------

DETECT = ["A 64 75.0 3+4j True\nBCD 25 60.0 5+6j False", "1 2 3 4\n5 6 7 8\n", "1 2.5\n3 4", "True 1\nfalse 2",
          "TRUE 0\nx 1", "73786976294838206464 17179869184 1024", "9223372036854775808 -9223372036854775809",
          "1_0 x10 010 1e5 1e400", "nan inf -inf infinity", "1j 2+3j (1+2j)", "x", "é \u20ac", "ı ſ TRUE",
          "1 2\n1j 3.5\na True", "99999999999999999999999999999999999999 1", "9" * 4400 + " 1",
          "true tr\u00fce\ntrUE FALSE", "\u0661 \u0662.5", "0 1", "- +", "1e5 1E5", "1+1 2"]
for text in DETECT:
    for encoding in (None, "bytes"):
        both(text, dtype=None, encoding=encoding)
        both(text.replace(" ", ","), dtype=None, encoding=encoding, delimiter=",", unpack=True)
        load(text, dtype=None, encoding=encoding, names="a,b")
        load(text, dtype=None, encoding=encoding, loose=False)
for text in ["1,,3\n,5,x\n", ",\n1,2\n", ",\n,\n", "1,\n", "a,\n,b\n", "1.5,\n,2\n", "True,\n,False\n", " ,1\n2, \n"]:
    for kwargs in [{}, {"filling_values": -999}, {"filling_values": "zz"}, {"filling_values": 0}, {"names": "x,y"},
                   {"missing_values": "x"}, {"filling_values": 1.5}, {"filling_values": True}, {"autostrip": True}]:
        both(text, dtype=None, delimiter=",", **kwargs)
        both(text, delimiter=",", **kwargs)
        load(text, dtype=int, delimiter=",", loose=False, **kwargs)
        load(text, delimiter=",", encoding="bytes", dtype=None, **kwargs)
        load(text, delimiter=",", dtype=dt("U3"), **kwargs)

both("0x10\n1", dtype=None)
both("0x10\n", dtype=None, missing_values="1,0x10")

# --- names --------------------------------------------------------------------

for kwargs in [BYTES, {"dtype": None}, {}]:
    load("gender age weight\nM 64.0 75.0\nF 25.0 60.0", names=True, **kwargs)
    load("\n#gender age weight\nM   21  72.100000\nF   35  58.330000\nM   33  21.99\n        ", names=True, **kwargs)
    load(("bytes", b"\n# gender age weight\nM   21  72.100000\nF   35  58.330000\n        "), names=True, **kwargs)
    for usecols in [("A", "C", "D"), "A, C,D", "A,x", (0, "D"), "0,1", (0, -1), 1, "D", ()]:
        both("A B C D\n aaaa 121 45 9.1", usecols=usecols, names=True, **kwargs)
        load("aaaa 121 45 9.1", usecols=usecols, **kwargs)
        load("A B C D\n aaaa 121 45 9.1", usecols=usecols, names=True, converters=[("C", "hex")], **kwargs)
for comments, names in itertools.product((None, "#", "c", "##"), (True, "a, b", ["x"], [], "", "a,a,a")):
    for text in ["col1 col2\n 1 2\n 3 4", "#a #b\n1 2\n", "x # a b\n1 2", "# a b # c\n1 2 3", "", "#\n1 2\n"]:
        load(text, comments=comments, names=names)
        load(text, comments=comments, names=names, dtype=None)
        load(text, comments=comments, names=names, dtype=[dt("i8"), dt("i8")])
for names in [("gender", "age", "weight"), ("x",), ("a", "b", "c", "d"), "a,b", ("x", "x", "x"), ("f0", "", "f1")]:
    names = names if isinstance(names, str) else list(names)
    for dtype in [dt({"names": ("g", "a", "w"), "formats": ("S1", "i4", "f4")}), None, float,
                  [dt("S1"), dt(float), dt(int)], dt("i4"), dt("U2")]:
        both("M 64.0 75.0\nF 25.0 60.0", dtype=dtype, names=names)
        load("M 64.0 75.0\nF 25.0 60.0", dtype=dtype, names=names, usecols=(0, 2))
txt = "A.A, B (B), C:C, file,\"q\"\n1, 2, 3.14,4,5"
for dtype, kwargs in itertools.product((None, int), [
    {}, {"replace_space": "", "deletechars": ""}, {"deletechars": ""}, {"replace_space": "-"}, {"deletechars": "B"},
    {"case_sensitive": False}, {"case_sensitive": "upper"}, {"case_sensitive": "lower"}, {"case_sensitive": "x"},
    {"excludelist": ["AA", "CC"]}, {"deletechars": "éA. "}, {"replace_space": "::"},
]):
    load(txt, delimiter=",", names=True, dtype=dtype, **kwargs)
for text in ["A,,C\n0,1,2\n3,4,5", ",,\n1,2,3", "f0,,f1\n1,2,3", "a a,a_a,a a\n1,2,3", "1,2,3\n4,5,6"]:
    for kwargs in [{}, {"dtype": None}, {"defaultfmt": "v%03i"}, {"dtype": None, "defaultfmt": "v%d_"},
                   {"defaultfmt": "%s"}, {"dtype": None, "defaultfmt": "%(a)i"}]:
        load(text, delimiter=",", names=True, **kwargs)
        load(text, delimiter=",", names="a,,c", **kwargs)
        load(text, delimiter=",", skip_header=1, dtype=[dt(int), dt(float), dt(float)],
             **{k: v for k, v in kwargs.items() if k != "dtype"})
load("0, 1, 2.3\n4, 5, 6.7", delimiter=",", dtype=None, defaultfmt="f%02i")
load("0, 1, 2.3\n4, 5, 6.7", delimiter=",", dtype=None, defaultfmt="same", names=None)
load("0, 1, 2.3\n4, 5, 6.7", delimiter=",", dtype=[dt(int), dt(float), dt(float)], defaultfmt="f_%02i")
load("1 2 3\n 4 5 6", dtype=[dt(int), dt(float), dt(int)], names="a")
for dtype in ([dt(int)] * 3, dt(int)):
    for usecols in ((0, 2, 4), ("A", "C", "E")):
        load("A,B,C,D,E\n0,1,2,3,4\n0,1,2,3,4", dtype=dtype, delimiter=",", usecols=usecols, names=True)

# --- delimiters ---------------------------------------------------------------

for delimiter in (3, 5, 0, -1, 1, 100, (5, 5, 4), (5, 5), (3,), (), (2, -1, 4), (0, 3), " ", "", None, "  ", "2"):
    for text in ["  1  2  3\n  4  5 67\n890123  4", "    A    B   C\n    0    1 2.3\n   45   67   9.", "1  2  3  4   5\n6  7  8  9  10"]:
        load(text, delimiter=delimiter)
        load(text, delimiter=delimiter, dtype=None, names=True)
        load(text, delimiter=delimiter, dtype=None, autostrip=True, invalid_raise=False)
both("1\t2\t3\n\t2\t\n1\t\t3", delimiter="\t")
load("01/01/2003  , 1.3,   abcde", delimiter=",", **BYTES)
load("01/01/2003  , 1.3,   abcde", delimiter=",", autostrip=True, **BYTES)
load("a||b| |c\n1||2|||3", delimiter="||", dtype=None, encoding=None)
load("1\u20031\x1c2\x852", dtype=None)

# --- missing and filling values -----------------------------------------------

for kwargs in [{"dtype": None}, {}, {"dtype": int}, {"dtype": dt("S4")}]:
    for missing in ["N/A", [(0, "N/A")], [("B", "N/A")], [("x", "N/A"), (None, ["2", "N/A"])], ["2", "N/A"], [(-1, "1")],
                    [(7, "1")], ["", "N/A", "9"], "0,1", [("B", ["N/A", " N/A"])]]:
        both("A,B\n0,1\n2,N/A", delimiter=",", missing_values=missing, names=True, **kwargs)
        both("0,1\n2,N/A", delimiter=",", missing_values=missing, **kwargs)
        load("0,1\n2,N/A", delimiter=",", missing_values=missing, usecols=(1, 0), **kwargs)
        load("0,1\n2,N/A", delimiter=",", missing_values=missing, loose=False, **kwargs)
data = "A, B, C\n0, 0., 0j\n1, N/A, 1j\n-9, 2.2, N/A\n3, -99, 3j"
abc = dt([("A", int), ("B", float), ("C", complex)])
for dtype in (None, abc):
    for missing in ["N/A", [(0, -9), (1, -99), (2, -999j)], [(0, -9), ("B", -99), ("C", -999j)], ["-9", "N/A", "N/A"], 3]:
        both(data, missing_values=missing, dtype=dtype, delimiter=",", names=True)
data = "N/A, 2, 3\n4, ,???"
filling = {"missing_values": [(0, "N/A"), ("b", " "), (2, "???")], "filling_values": [(0, 0), ("b", 0), (2, -999)]}
for usecols in (None, (0, -1), (2, 1), "b"):
    kwargs = {} if usecols is None else {"usecols": usecols}
    both(data, delimiter=",", dtype=int, names="a,b,c", **filling, **kwargs)
    both(data, delimiter=",", dtype=None, names="a,b,c", **filling, **kwargs)
for fill in [0, -1, None, [1, 2], [1, 2, 3, 4, 5, 6], (7, None, 9), [(1, 5), (-1, 6)], [(9, 1)], [("x", 1)], "7", 2.5,
             b"3", 1j, 2**70, True, [], ()]:
    for dtype in (int, None, float, dt("S2"), dt("U2"), dt("i2,f4,S3,U2"), dt("?")):
        both("1,2,*,4\n5,*,7,8\n", delimiter=",", dtype=dtype, missing_values="*", filling_values=fill)
        load("1, 2, 3\n1, , 5\n0, 6, \n", delimiter=",", dtype=dtype, filling_values=fill)
for dtype in (None, float):
    both("A,B\n0,1.5\n2,-999.00", dtype=dtype, delimiter=",", missing_values="-999.0", names=True)
    both("1 2 3\n4 5 6\n", dtype=dtype, missing_values="2,5")
    both("True 2 3\nFalse 5 6\n", dtype=dtype, missing_values="2,5")

# --- dtypes -------------------------------------------------------------------

fancy = dt([("x", int), ("y", [("t", int), ("s", float)])])
both("1,2,3.0\n4,5,6.0\n", dtype=fancy, delimiter=",")
both("1,2,3.0\n4,5,6.0\n", dtype=fancy, delimiter=",", missing_values="4")
shaped = dt([("name", "S4"), ("x", float), ("y", float), ("block", int, (2, 3))])
both("aaaa  1.0  8.0  1 2 3 4 5 6", dtype=shaped)
both("aaaa  1.0  8.0  1 2 3 4 5", dtype=shaped)
both("aaaa  1.0  8.0  1 2 3 4 5 6 7", dtype=shaped)
both("JOE 70.1 25.3\nBOB 60.5 27.9", usecols=(0, 2), dtype=dt([("stid", "S4"), ("temp", "f8")]))
for dtype in [dt("i4,f8", align=True), dt([("a", "i4"), ("b", "i4", (1,))]), dt([]), dt("V3"), dt("(2,)f8"),
              dt([(("title", "a"), "i4"), ("b", "f8")]), dt("S,U"), dt([("a", [("b", "i4")])]), dt("i4,,f8".replace(",,", ",")),
              dt({"names": ["a", "b"], "formats": ["i4", "f8"], "offsets": [8, 0]}), dt([("a", [("b", "i4"), ("c", "i4")])])]:
    for text in ["1 2\n3 4", "1 2 3\n4 5 6", "1\n2", "x y"]:
        both(text, dtype=dtype)
        load(text, dtype=dtype, usecols=(0,))
        load(text, dtype=dtype, names="q,r")
        load(text, dtype=dtype, usecols=(1, 0), names=["q", "r", "s"])

# --- converters ---------------------------------------------------------------

NAMES = [n for n in textio.CONVERTERS if n not in ("tuple", "list", "array", "array0", "none", "big")]
for name, dtype in itertools.product(NAMES, (None, float, int, dt("S3"), dt("i4,f8,S4"), dt("U"))):
    for encoding in (None, "bytes"):
        both("2009,23,46\n1,,x", delimiter=",", dtype=dtype, converters=[(0, name)], encoding=encoding)
        load("2009,23,46\n1,,x", delimiter=",", dtype=dtype, converters=[(1, name), (2, "str")], encoding=encoding)
        load("5,\n,6", delimiter=",", dtype=dtype, converters=[(1, name)], encoding=encoding, filling_values=7)
    load("2009\n1", dtype=dtype, converters=[(0, name)])
    load("", dtype=dtype, converters=[(0, name)])
for kwargs in [{"dtype": int}, {"dtype": None}, {}, {"dtype": int, "usecols": (1, 3)}, {"usecols": (1, 3), "dtype": None},
               {"names": "a,b,c,d,e"}, {"names": "a,b,c,d,e", "usecols": ("b", "d")}, {"filling_values": 3}]:
    for conv in [[(3, "or999")], [(-2, "or999")], [("d", "or999")], [(9, "int")], [("zz", "int")], [], [(1, "bytes"), (3, "or999")],
                 [(3, "float")], [(3, "int")], [("b", "half")]]:
        both("1,2,3,,5\n6,7,8,9,10\n", delimiter=",", converters=conv, **kwargs)
load("1 21\n  3 42\n", usecols=(1,), converters=[(0, "hex")])
load("1 21\n  3 42\n", usecols=(1,), converters=[(1, "hex")])
load("q1,2\nq3,4", delimiter=",", converters=[(0, "skip1")])
load("D01N01,10/1/2003 ,1 %,R 75\r\nL24U05,12/5/2003, 2 %,1\r\nD02N03,10/10/2004,R 1,,", delimiter=",",
     converters=[(2, "percent")], **BYTES)
load("skip,skip,2001-01-01,1.0,skip", delimiter=",", dtype=float, usecols=(2, 3), converters=[(2, "bytes")])
load(("path", b"skip,skip,2001-01-01\xcf\x96,1.0,skip"), delimiter=",", dtype=float, usecols=(2, 3),
     converters=[(2, "str")], encoding="UTF-8")
load("1, 1, 1, 1, -1.1\n" * 5, delimiter=",", converters=[(4, "bytes_abc")], dtype=dt([(c, int) for c in "abcde"]),
     encoding="bytes")

# --- encodings ----------------------------------------------------------------

latin1 = b"norm1,norm2,norm3\ntest1,testNonethe\xf6\xfc\xf6,test3\nnorm1,norm2,norm3\n"
utf8 = "norm1,norm2,norm3\nnorm1,\xf6\xfc\xf6,norm3\ntest1,testNonethe\u03d6,test3\n".encode()
SOURCES = [("bytes", latin1), ("bytes", utf8), ("path", utf8), ("gz", utf8), ("path", latin1),
           ("bytes", b"0,testNonethe\xf6\xfc\xf6"), ("path", b"0,x\xcf\x96"), ("lines", latin1.splitlines()),
           ("gen", [b"0", b"1", b"2"]), ("lines", ["1", b"\xe9", "2"]), ("str", utf8.decode())]
for source, encoding in itertools.product(SOURCES, ("bytes", "latin1", "UTF-8", "ascii", None, "nope")):
    for dtype in (None, dt("S"), float):
        load(source, dtype=dtype, comments=None, delimiter=",", encoding=encoding)
load(("bytes", b"\xff\xfeh\x04 \x00i\x04 \x00j\x04"), dtype=None, encoding="UTF-16")
load("test1,testNonetherestofthedata", comments=None, delimiter=",", **BYTES)
for sep in ("\n", "\r\n", "\r"):
    for kind in ("path", "gz", "bytes"):
        load((kind, ("0 1 2" + sep + "3 4 5").encode()))
for source in [("str", ""), ("bytes", b"\n\n"), ("lines", []), ("lines", ["# a"]), ("gen", [])]:
    for kwargs in [{}, {"names": True}, {"names": "a,b"}, {"dtype": None}, {"skip_header": 1}, {"usecols": (0, 1)},
                   {"dtype": dt("i4,i4")}, {"dtype": dt("S")}, {"dtype": None, "names": "a", "ndmin": 2},
                   {"dtype": None, "usecols": (0, 1), "names": "a,b"}, {"dtype": None, "usecols": (0,), "converters": [(0, "str")]}]:
        both(source, **kwargs)

g.save()
objects.save()
