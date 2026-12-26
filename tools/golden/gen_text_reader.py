"""`_load_from_filelike`, the parser behind `np.loadtxt`, and random texts for all readers."""

import itertools
import random

from golden import *
import numpy as np
import textio

g = Golden("core", "text_reader", duplicates="skip")
rng = random.Random(20260412)


def read(source, dtype, **kwargs):
    return g.case("reader", textio.reader, source, dtype=np.dtype(dtype), **kwargs)


# --- line ends and pieces of files --------------------------------------------

for newline in ("\r", "\n", "\r\n"):
    text = '0\n1\n"2\n"\n3\n4 #\n'.replace("\n", newline)
    pieces = [text[i:i + 3] for i in range(0, len(text), 3)]
    for skiplines, (kind, content) in itertools.product((0, 1, 2, 3), [("str", text), ("chunks", pieces), ("chunks", list(text))]):
        read((kind, content), "U10", filelike=True, quote='"', comment="#", skiplines=skiplines)
        read((kind, content), "U10", filelike=True, quote=None, comment=None, delimiter=",", skiplines=skiplines)
read(("chunks", ["1,2\n", "3,4", "", "5,6\n"]), "i4", filelike=True)
read(("chunks", ["1,2\n", b"3,\xc3\xa94", "\n5,\U0001f600\n"]), "U4", filelike=True)
read(("chunks", ["1,2\n", b"3,\xff4"]), "U4", filelike=True)
read(("chunks", ["1,2\n", b"3,\xff4"]), "U4", filelike=True, encoding="latin1")
for unit in ("j", "i", "J", "x"):
    for field in ("1+2j", "1+2i", "3x", "1+2J", "(2i)"):
        read(("lines", [field]), "c16", filelike=False, imaginary_unit=unit)
for max_rows, usecols in itertools.product((-1, 0, 1, 5), (None, [1], [-1, 0], [])):
    read(("lines", ["1,2,3", "4,5,6"]), "f8", filelike=False, max_rows=max_rows, usecols=usecols)
for converters, byte_converters, c_byte_converters in itertools.product((None, "is_bytes", "upper", [(1, "len")]), (False, True), (False, True)):
    for dtype in ("U5", "S5", "f8"):
        read(("lines", ["1,2", "4,5"]), dtype, filelike=False, converters=converters, byte_converters=byte_converters,
             c_byte_converters=c_byte_converters)
for character in ("", "ab", "\n", "\r"):
    for name in ("delimiter", "comment", "quote", "imaginary_unit"):
        read(("lines", ["1"]), "f8", filelike=False, **{name: character})

# --- random texts -------------------------------------------------------------

TOKENS = ["0", "1", "23", "-4", "+5.5", "1e3", "nan", "x", "", "a b", "3+4j", "é", "\u20ac", "\U0001f600", " ", "\t", "\0"]
MARKS = [",", ",", ";", " ", "\n", "\n", "\r\n", "\r", '"', "'", "#", '""', "\u2003", "//"]


def random_text(marks=MARKS, tokens=TOKENS):
    simple = rng.random() < 0.5
    out = []
    if simple:
        columns = rng.randrange(1, 5)
        delimiter = rng.choice([",", " ", ";", ", "])
        newline = rng.choice(["\n", "\n", "\r\n", "\r"])
        for _ in range(rng.randrange(1, 6)):
            row = [rng.choice(tokens[:7]) for _ in range(columns)]
            if rng.random() < 0.15:
                row.append(rng.choice(tokens))
            if rng.random() < 0.15:
                row[0] = f'"{rng.choice(tokens)}{rng.choice(marks)}"'
            out.append(delimiter.join(row) + rng.choice(["", "", "", " # c", " "]) + newline)
    else:
        for _ in range(rng.randrange(1, 16)):
            out.append(rng.choice(tokens))
            if rng.random() < 0.8:
                out.append(rng.choice(marks))
    return "".join(out)


def cut(text):
    """The text in pieces of random length."""
    out = []
    while text:
        n = rng.randrange(1, 9)
        out.append(text[:n])
        text = text[n:]
    return out


def maybe(value, chance):
    return value if rng.random() < chance else None


DTYPES = ["f8", "i8", "i2", "u4", "?", "f4", "c16", "U3", "S3", "i4,f8", "U2,f4,S2", "(2,)f8", "U7"]
for _ in range(2500):
    text = random_text()
    filelike = rng.random() < 0.5
    if filelike:
        source = rng.choice([("str", text), ("chunks", cut(text))])
    else:
        source = ("lines", rng.choice([text.splitlines(True), text.splitlines(), text.split("\n"), cut(text)]))
    kwargs = {"filelike": filelike, "delimiter": rng.choice([",", ",", " ", ";", None, None, "x"]),
              "comment": maybe("#", 0.7), "quote": maybe(rng.choice("\"'"), 0.6)}
    if rng.random() < 0.2:
        kwargs["skiplines"] = rng.randrange(4)
    if rng.random() < 0.2:
        kwargs["max_rows"] = rng.randrange(-1, 4)
    if rng.random() < 0.2:
        kwargs["usecols"] = [rng.randrange(-3, 4) for _ in range(rng.randrange(1, 4))]
    if rng.random() < 0.15:
        kwargs["converters"] = rng.choice(["minus1", "len", [(0, "minus1")], [(rng.randrange(-3, 4), "half")]])
    read(source, rng.choice(DTYPES), **kwargs)

for _ in range(1500):
    text = random_text()
    kwargs = {"dtype": np.dtype(rng.choice(DTYPES + ["U", "S", "U", "S"]))}
    kwargs["delimiter"] = rng.choice([",", ",", " ", ";", None, None])
    if rng.random() < 0.3:
        kwargs["comments"] = rng.choice([None, "//", ["#", ";"], ["#"], '"'])
    if rng.random() < 0.3:
        kwargs["quotechar"] = rng.choice("\"'")
    if rng.random() < 0.2:
        kwargs["skiprows"] = rng.randrange(4)
    if rng.random() < 0.2:
        kwargs["max_rows"] = rng.randrange(4)
    if rng.random() < 0.2:
        kwargs["ndmin"] = rng.randrange(3)
    if rng.random() < 0.2:
        kwargs["unpack"] = True
    if rng.random() < 0.2:
        kwargs["usecols"] = [rng.randrange(-3, 4) for _ in range(rng.randrange(1, 4))]
    kind = rng.choice(["str", "bytes", "path", "lines", "lines"])
    content = {"str": text, "lines": text.splitlines(rng.random() < 0.5)}.get(kind, text.encode())
    if kind == "path" and rng.random() < 0.3:
        kwargs["encoding"] = rng.choice(["utf-8", "latin1", "ascii"])
    if kind == "path" and not text.strip():
        continue
    try:
        g.case("loadtxt", textio.loadtxt, (kind, content), **kwargs)
    except Unencodable:
        pass

for _ in range(3000):
    text = random_text()
    kwargs = {"dtype": rng.choice([None, None, None, np.dtype(float), np.dtype(int)] + [np.dtype(d) for d in DTYPES])}
    kwargs["delimiter"] = rng.choice([",", ",", " ", ";", None, None, 2, (1, 3, 2)])
    options = {
        "comments": [None, "//", ";"], "skip_header": [1, 2], "skip_footer": [1, 2, 3], "names": [True, "a,b", ["x", "y", "z"]],
        "usecols": [0, (0, 1), (1, -1), "a", ("a", "b")], "missing_values": ["x", "1,23", [(0, "1")], ["0", "x"]],
        "filling_values": [0, 9.5, "?", [1, 2], [(0, 5)]], "autostrip": [True], "usemask": [True], "loose": [False],
        "invalid_raise": [False], "max_rows": [1, 2, 3], "ndmin": [1, 2], "unpack": [True], "encoding": ["bytes", "utf-8", "latin1"],
        "converters": [[(0, "minus1")], [(1, "upper")], [("a", "len")], [(0, "bytes")], [(-1, "half")]],
    }
    for name, values in options.items():
        if rng.random() < (0.5 if name == "invalid_raise" else 0.15):
            kwargs[name] = rng.choice(values)
    kind = rng.choice(["str", "bytes", "path", "lines"])
    content = {"str": text, "lines": text.splitlines(rng.random() < 0.5)}.get(kind, text.encode())
    if kind == "path" and not text.strip():
        continue
    try:
        with np.errstate(all="ignore"):
            if not textio.gives_objects(textio.genfromtxt, (kind, content), **kwargs):
                g.case("genfromtxt", textio.genfromtxt, (kind, content), **kwargs)
    except Unencodable:
        pass

# --- random bytes in every encoding -------------------------------------------

CODECS = ["utf-8", "utf-8-sig", "ascii", "latin1", "utf-16", "utf-16-le", "utf-16-be", "utf-32", "utf-32-le", "utf-32-be"]
PIECES = [b"\xc3\xa9", b"\xe2\x82\xac", b"\xf0\x9f\x98\x80", b"\xc0\x80", b"\xed\xa0\x80", b"\xf4\x90\x80\x80", b"\xff", b"\xe2\x82", b"\xf0\x9f",
          b"\x80", b"\xc3", b"a", b"b\0", b"\0c", b"\xff\xfe", b"\xfe\xff", b"\xef\xbb\xbf", b"\xff\xfe\0\0", b"\0\0\xfe\xff",
          b"\0\0\0d", b"e\0\0\0", b"\x3d\xd8\x00\xde", b"\xd8\x3d\xde\x00", b"\x00\xd8", b"\xd8\x00", b"\0\0\x11\0", b"\r\0", b"\0\r", b"\r", b"\r\n"]
for codec in CODECS:
    for _ in range(150):
        data = b"".join(rng.choice(PIECES) for _ in range(rng.randrange(1, 7)))
        if rng.random() < 0.3:
            text = "".join(rng.choice(["a", "é", "\u20ac", "\U0001f600"]) for _ in range(5))
            data = text.encode(codec, "ignore")[: rng.randrange(1, 30)]
        for kind in ("path", "lines"):
            content = data if kind == "path" else [data]
            g.case("loadtxt", textio.loadtxt, (kind, content), dtype=np.dtype("U40"), encoding=codec, delimiter="\1", comments=None, skiprows=0)
for codec in CODECS:
    # Characters across the borders of the blocks that a text file decodes at once.
    text = "".join(rng.choice("aé\u20ac\U0001f600") if codec not in ("ascii", "latin1") else "b" for _ in range(9000))
    text = "\r\n".join(text[i:i + 45] for i in range(0, 9000, 45))
    g.case("loadtxt", textio.loadtxt, ("path", text.encode(codec)), dtype=np.dtype("U45"), encoding=codec)
    if codec not in ("ascii", "latin1"):
        data = text.encode(codec)[:-1] + b"\xff"
        g.case("loadtxt", textio.loadtxt, ("path", data), dtype=np.dtype("U45"), encoding=codec)
NAMES = ["utf8", "UTF_8", "U8", "utf 8", "utf--8", "cp65001", "us-ascii", "646", "iso-8859-1", "ISO_8859_1", "l1", "latin", "Latin-1", "latin 1",
         "cp819", "8859", "utf16", "utf_16", "u16", "utf-16le", "UTF-16BE", "unicodebigunmarked", "utf32", "U32", "utf_32_le", "utf-8 ", " utf-8", "", "x\0y",
         "é", "utf-7x", "utf.8", "utf-8sig", "utf_8_sig", "latin_1_x"]
for name in NAMES:
    for kind in ("path", "bytes"):
        g.case("loadtxt", textio.loadtxt, (kind, b"1 2"), encoding=name)

g.save()
