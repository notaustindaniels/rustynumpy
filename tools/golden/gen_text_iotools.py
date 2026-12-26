"""The helpers of `genfromtxt` in `numpy/lib/_iotools.py`, after `test__iotools.py`, and
`np.fromregex`."""

import itertools
import re

from golden import *
from golden import _exception_name as golden_name
import numpy as np
import textio
from numpy.lib import _iotools as iotools
from numpy.lib._iotools import LineSplitter, NameValidator, StringConverter

g = Golden("core", "text_iotools", duplicates="skip")


def dt(*args, **kwargs):
    return np.dtype(*args, **kwargs)


# --- LineSplitter -------------------------------------------------------------


def split(line, delimiter, comments, autostrip):
    return LineSplitter(delimiter, comments, autostrip)(line)


LINES = [" 1 2 3 4  5 # test", "", "\n", "\r\n", " \n", "# only", "a", " 1,2,3,4,,5 # test", " 1,2,3,4; 5 # test", ",", " , ",
         "  1  2  3  4     5   # test", "     1  3  4  5  6# test", "     1  3  4  5     6# test", "a  b\t c\n", "\t1\t\t2\t\r\n",
         "é,\u20ac\u2003,x", "\u2003 a \u2003", "1;;2;;;3", "a#b#c", "x\n\ny\n", "123456789\n", "\x1ca,b\x1c"]
DELIMITERS = [None, ",", ";", " ", "\t", ";;", "", "#", 1, 3, 20, 0, -2, (3, 6, 6, 3), (6, 6, 9), (6, 6, -4, 9), (-3, 5), (), (0, 0)]
for line, delimiter, comments, autostrip in itertools.product(LINES, DELIMITERS, ("#", None, "# ", "", "\u20ac"), (True, False)):
    g.case("split", split, line, delimiter, comments, autostrip)

# --- NameValidator ------------------------------------------------------------


def validate(names, defaultfmt="f%i", nbfields=None, **kwargs):
    return NameValidator(**kwargs)(names, defaultfmt, nbfields)


NAME_LISTS = [[], ["a"], ["A", "a", "b", "c"], ["dates", "data", "Other Data", "mask"], ["a", "a", "b", "c", "a"], ["", "", ""],
              ["f0", "", "f1", ""], ["a", "file", "print", "return", "File"], [" sp ace ", "é!x", "~!@#$%^&*()-=+~\\|]}[{';: /?.>,<\"_"],
              ["a_1", "a", "a"], ["\u01c6", "stra\u00dfe", "\u0130x", "\u03a3"], ["a\tb", "\n"], ["mask", "mask", "mask_1"], ['"a"', "''"]]
for names, kwargs in itertools.product(NAME_LISTS, [
    {}, {"case_sensitive": True}, {"case_sensitive": False}, {"case_sensitive": "upper"}, {"case_sensitive": "lower"},
    {"case_sensitive": "Upper"}, {"case_sensitive": "u"}, {"excludelist": ["dates", "data", "mask"]}, {"excludelist": ["a", "A"]},
    {"deletechars": ""}, {"deletechars": "aé"}, {"deletechars": "", "replace_space": ""}, {"replace_space": ""},
    {"replace_space": "+"}, {"replace_space": "ab", "deletechars": "b"}]):
    g.case("validate", validate, names, **kwargs)
    for defaultfmt in ("f%i", "v%02d", "%.1f", "%s"):
        for nbfields in (None, 0, 1, 4, 8):
            g.case("validate", validate, names, defaultfmt, nbfields, **kwargs)
for defaultfmt in ("%q", "%d%d", "%(a)s", ""):
    g.case("validate", validate, ["a"], defaultfmt, None)
    g.case("validate", validate, ["", "b"], defaultfmt, None)

# --- dtypes -------------------------------------------------------------------


def easy_dtype(formats, names, defaultfmt, **kwargs):
    return iotools.easy_dtype(formats, names=names, defaultfmt=defaultfmt, **kwargs)


nested = dt([("a", int), ("b", [("ba", float), ("bb", "S3")]), ("c", "i4", (2, 3))])
FORMATS = [dt(float), dt("i4, f8"), dt([("a", int), ("b", float)]), dt("U5"), dt("S"), dt("M8[D]"), dt(">i4"), dt("V3"), nested, dt([]),
           [dt(int), dt(float), dt(float)], [dt("S3")], [], dt("O"), dt([("a b", int), ("a!b", int), ("file", "S2")]), dt("i4, i4", align=True),
           dt([(("title", "a"), int), ("b", int)]), dt("(2,)i4"), dt([("f0", int), ("f1", int)])]
NAMES = [None, [], ["a"], ["a", "b", "c"], ["", "b"], ["x", "x", "y", "z"], [" a a", "file", "f0"], ["", "", ""]]
for formats, names, defaultfmt in itertools.product(FORMATS, NAMES, ("f%i", "f%02i", "same")):
    g.case("easy_dtype", easy_dtype, formats, names, defaultfmt)
    g.case("easy_dtype", easy_dtype, formats, names, defaultfmt, case_sensitive="upper", deletechars="", excludelist=["a", "A A"])
g.case("easy_dtype", easy_dtype, dt(float), "a,b, c", "f%i")
g.case("easy_dtype", easy_dtype, [dt(int), dt(float)], "a", "f%i")
for dtype in [dt(float), nested, dt("(2,3)i4"), dt([]), dt([("a", []), ("b", "O")]), dt([("block", int, (2, 3))]),
              dt([("a", "f8"), ("a_n", [("x", nested, (2,)), ("y", "U1")])]), dt([(("aa", "a"), "f8"), (("bb", "b"), "f8")])]:
    for flatten_base in (False, True):
        g.case("flatten_dtype", iotools.flatten_dtype, dtype, flatten_base)
    if dtype.names is not None:
        g.case("has_nested_fields", iotools.has_nested_fields, dtype)

# --- StringConverter ----------------------------------------------------------


def type_name(t):
    return str(t) if isinstance(t, np.dtype) else t.__name__


def script(start, steps):
    """Make a converter, call its methods and show what it is after each step."""
    out = []

    def attempt(fn):
        try:
            out.append(("ok", fn()))
        except Exception as e:
            if golden_name(e) is None:
                raise
            out.append((type(e).__name__, str(e)))

    def make(first=None, default=None, missing=None, locked=False):
        return StringConverter(textio.CONVERTERS.get(first, first) if isinstance(first, str) else first, default, missing, locked)

    try:
        conv = make(*start)
    except Exception as e:
        return [(type(e).__name__, str(e))]
    show = lambda: out.append((conv._status, conv._locked, conv.default, type_name(conv.type), sorted(conv.missing_values)))
    show()
    for name, *args in steps:
        if name == "call":
            attempt(lambda: conv(*args))
        elif name == "loose":
            attempt(lambda: conv._loose_call(*args))
        elif name == "upgrade":
            attempt(lambda: conv.upgrade(*args))
        elif name == "iterupgrade":
            attempt(lambda: conv.iterupgrade(*args))
        else:
            func, *rest = args
            attempt(lambda: conv.update(textio.CONVERTERS[func], *rest))
        show()
    return out


TEXTS = ["", "0", "1", "-1", " 1", "1.5", "nan", "1j", "x", "TRUE", "False ", "9223372036854775808", "1" + "0" * 20, "é", "\u4e00", "1_0", "N/A"]
STARTS = [(), (None, 0), (None, 7), (None, "zz", ["N/A", "x"]), (None, None, None, True), (None, "", ["1"])]
STARTS += [(dt(c),) for c in "?bilqLQefdFDgGSU"] + [(dt("M8[D]"),), (dt("M8"),), (dt("m8[s]"),), (dt("i4,f8"),), (dt("S3"), 5, ["a"]), (dt(int), -9, ["N/A"], True)]
STARTS += [(name,) for name in ("int", "float", "str", "bytes", "hex", "len", "complex", "abc", "value_error", "type_error", "is_bytes", "half")]
STARTS += [("int", 3), ("float", 2.5, ["N/A"], True), ("abc", True)]
simple = [("call", t) for t in TEXTS] + [("loose", t) for t in TEXTS]
for start in STARTS:
    g.case("converter", script, start, simple)
    for t in TEXTS:
        g.case("converter", script, start, [("upgrade", t), ("upgrade", "1.5"), ("call", "x")])
        g.case("converter", script, start, [("iterupgrade", ["1", t, "0"]), ("call", ""), ("iterupgrade", [])])
for start in [(), (None, 5, ["N/A"]), (dt(float), None, None, True)]:
    for func in ("int", "float", "str", "bytes", "hex", "upper", "minus1", "true", "value_error", "type_error"):
        for rest in [(), (3,), (None, "2.5"), (None, ""), (1.5, "x", ["q", "1"], True), (None, "7", None), (b"b", "x", ["N/A"])]:
            g.case("converter", script, start, [("update", func, *rest), ("call", "12"), ("call", "q"), ("upgrade", "y"), ("call", "")])


def upgraded(entries, start, steps):
    """The same with more functions in the mapper."""
    old = StringConverter._mapper[:]
    try:
        for name, default in entries:
            StringConverter.upgrade_mapper(textio.CONVERTERS[name], default)
        return script(start, steps)
    finally:
        StringConverter._mapper[:] = old


for entries in [[], [("hex", 7)], [("percent", -1.5), ("len", 3)], [("abc", "d")]]:
    for start in [(), (dt("S"),), (dt("U"),), (dt(int),)]:
        g.case("upgraded", upgraded, entries, start, [("upgrade", "5%"), ("upgrade", "zz"), ("upgrade", "é"), ("upgrade", "1")])

# --- fromregex ----------------------------------------------------------------


def fromregex(source, dtype, text, found, encoding=None):
    """`text` and `found` tell the tests what the regular expression sees and finds."""
    return np.fromregex(textio.open_source(source), pattern, dtype, encoding=encoding)


REGEX = [
    (r"([0-9.]+)\s+(...)", "1.312 foo\n1.534 bar\n4.444 qux", [("num", "f8"), ("val", "S3")]),
    (r"(\d+)\s+(...)", "1312 foo\n1534 bar\n4444 qux", [("num", "i4"), ("val", "S3")]),
    (r"(\d+)\s+(...)", "1312 foo\n1534 bar\n4444 qux", [("num", "i4"), ("val", "U"), ("x", "f8")]),
    (r"(\d+)\s+(...)", "1312 foo\n1534 bar\n4444 qux", [("num", "i4")]),
    (r"(\d+)\s+(...)", "none", [("num", "i4"), ("val", "S3")]),
    (r"(\d+)\s+...", "1312 foo\n1534 bar\n4444 qux", [("num", "f8")]),
    (r"(\d+)\s+...", "1312 foo\n1534 bar\n4444 qux", [("num", "f8"), ("x", "f8")]),
    (r"\d+", "1 2 33", [("num", "u1")]),
    (r"\d+", "1 2 333", [("num", "u1")]),
    (r"\w", "abc", [("num", "f8")]),
    (r"\d", "123", "f8"),
    (r"\d", "123", []),
    (r"(\d)?(\w)", "1ab2c", [("num", "S1"), ("val", "S1")]),
    (r"(\d)?(\w)", "1ab2c", [("num", "f8"), ("val", "S1")]),
    (r"(?u)([0-9.]+)\s+(\w+)", "1.312 foo\u03d6 \n1.534 bar\n4.444 qux", [("num", "f8"), ("val", "U4")]),
    (r"(?u)([0-9.]+)\s+(\w+)", "1.312 foo\u03d6 \n1.534 bar\n4.444 qux", [("num", "f8"), ("val", "S4")]),
    (r"(\d+)\r?\n", "1\r\n2\r\n", [("num", "i8", (2,))]),
    (r"(.*)\n?", "a\nbb\n", [("num", "S")]),
    (r"(.*)\n?", "a\nbb\n", [("num", [("a", "S1"), ("b", "S1")])]),
]
for regex, text, dtype in REGEX:
    dtype = dt(dtype)
    for kind, encoding in [("str", None), ("bytes", None), ("path", None), ("path", "utf-8"), ("path", "utf-16"), ("gz", "latin1")]:
        content = text if kind == "str" else text.encode(encoding or "utf-8", "replace")
        if kind == "bytes":
            pattern, seen = re.compile(regex.replace("(?u)", "").encode()), content
        else:
            pattern, seen = re.compile(regex), text
            if kind != "str":
                seen = content.decode(encoding or "utf-8").replace("\r\n", "\n")
        kwargs = {} if encoding is None else {"encoding": encoding}
        g.case("fromregex", fromregex, (kind, content), dtype, seen, pattern.findall(seen), **kwargs)
pattern = re.compile("x")
g.case("fromregex", fromregex, ("path", b"a\xff"), dt("i4,i4"), "", [], encoding="ascii")
g.case("fromregex", fromregex, ("path", b"a\xff"), dt("i4,i4"), "", [], encoding="nope")

g.save()
