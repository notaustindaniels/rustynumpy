"""Generates the expected values in data/ with a stock NumPy.

Usage: python gen_fixtures.py [file ...]

The files were written with NumPy 2.5.3 on Python 3.13 (x86-64 Linux).  They
are plain text.  A line consists of tokens separated by single spaces:

    12  -3        integers
    T  F          booleans
    1.5  nan      floats, which round-trip; complex numbers are 1.5,-2.0
    'a\\x20\\u03b1'  strings, with everything escaped that is not a letter,
                  digit or ASCII punctuation other than ' and \\
    -             null, or an argument that was not given

`>` separates arguments from results, and `!` is followed by the exception that
was raised.  If there is a cause, it comes after ` <- `.  Messages are escaped
like strings, except for spaces and quotes.  What the lines of each file mean is
explained at the functions below.
"""

import collections
import os
import sys

import numpy as np
from numpy._core import _multiarray_umath as mu
from numpy._core import umath as um

MAX = 2**63 - 1
rng = np.random.default_rng(20250503)


def randint(low, high):
    return int(rng.integers(low, high))


def pick(items):
    return items[randint(0, len(items))]


def escape(text, special):
    out = []
    for c in text:
        code = ord(c)
        if 0x20 <= code < 0x7F and c not in special:
            out.append(c)
        elif code < 0x100:
            out.append(f"\\x{code:02x}")
        elif code < 0x10000:
            out.append(f"\\u{code:04x}")
        else:
            out.append(f"\\U{code:08x}")
    return "".join(out)


def quote(text):
    if isinstance(text, bytes):
        text = text.decode("latin1")
    return "'" + escape(text, " '\\") + "'"


def token(value):
    if value is None:
        return "-"
    if isinstance(value, (bool, np.bool)):
        return "T" if value else "F"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return repr(float(value))
    if isinstance(value, (complex, np.complexfloating)):
        value = complex(value)
        return f"{value.real!r},{value.imag!r}"
    return quote(value)


def tokens(values):
    return " ".join(map(token, values))


def describe(error):
    text = escape(f"{type(error).__name__}: {error}", "\\")
    if error.__cause__ is not None:
        text += " <- " + describe(error.__cause__)
    return text


ALPHABETS = [
    "ab",
    "a \t\n",
    "+-0 1a",
    "aAbB1 \tZz\n\r",
    "a\x00b",
    "a\xe9\xc9\u4e00\U0001f600",
    # Title case, a letter without case, digits that are not decimal, numbers
    # that are not digits, and the odd whitespace characters.
    "aB\u01c5\u0661\xb2\xbd\u3000\x1c\x85\xaa\u0345",
]


def random_text(alphabet, max_len):
    return "".join(pick(alphabet) for _ in range(randint(0, max_len + 1)))


def substring(text, max_len):
    start = randint(0, len(text) + 1)
    return text[start : start + randint(0, max_len + 1)]


def bounds(size):
    """Arguments `start` and `end`."""
    if randint(0, 3) == 0:
        return 0, MAX
    extremes = [MAX, -MAX - 1, 0]
    return tuple(
        pick(extremes) if randint(0, 12) == 0 else randint(-size - 2, size + 3)
        for _ in range(2)
    )


def random_inputs(ufunc, kinds, alphabet, max_len):
    """Arguments for one element of any of the string ufuncs.

    `kinds` has a letter for every input, uppercase for strings.
    """
    s = random_text(alphabet, max_len)
    size = len(s)
    if ufunc in ("find", "rfind", "index", "rindex", "count", "startswith", "endswith"):
        if ufunc in ("index", "rindex"):
            return [s, substring(s, 2), 0, MAX]
        return [s, substring(s, 3), *bounds(size)]
    if ufunc == "_replace":
        return [s, substring(s, 2), random_text(alphabet, 3), randint(-1, 5)]
    if ufunc == "multiply":
        factor = randint(0 if "L" in kinds else -1, 4)
        return [s, factor] if kinds[0] in "SUT" else [factor, s]
    if ufunc.startswith("_expandtabs"):
        return [s, randint(-1, 9)]
    if ufunc in ("_center", "_ljust", "_rjust"):
        return [s, randint(-2, max_len + 6), pick("*0 ")]
    if ufunc == "_zfill":
        return [s, randint(-2, max_len + 6)]
    if ufunc in ("_partition", "_rpartition"):
        return [s, substring(s, 2) or pick(alphabet)]
    if ufunc == "_slice":
        return [s, randint(-9, 9), randint(-9, 9), pick([1, 1, 2, 3, -1, -2, MAX, -MAX])]
    if ufunc in ("_lstrip_chars", "_rstrip_chars", "_strip_chars"):
        return [s, random_text(alphabet, 3)]
    if len(kinds) == 1:
        return [s]
    # Comparisons, add, minimum and maximum.
    return [s, pick([s, substring(s, max_len), random_text(alphabet, max_len)])]


def fixed_width_loops():
    """The loops for `S` and `U` with their operands, inputs before `>`."""
    both = {
        "add": ["XX>X"],
        "multiply": ["Xl>X", "lX>X"],
        "str_len": ["X>p"],
        "_replace": ["XXXl>X"],
        "_expandtabs_length": ["Xl>p"],
        "_expandtabs": ["Xl>X"],
        "_zfill": ["Xl>X"],
        "_partition_index": ["XXl>XXX"],
        "_rpartition_index": ["XXl>XXX"],
        "_slice": ["Xppp>X"],
    }
    for name in ("equal", "not_equal", "less", "less_equal", "greater", "greater_equal"):
        both[name] = ["XX>?"]
    for name in ("alpha", "alnum", "digit", "space", "lower", "upper", "title"):
        both["is" + name] = ["X>?"]
    for name in ("find", "rfind", "index", "rindex", "count"):
        both[name] = ["XXll>p"]
    for name in ("startswith", "endswith"):
        both[name] = ["XXll>?"]
    for side in ("l", "r", ""):
        both[f"_{side}strip_whitespace"] = ["X>X"]
        both[f"_{side}strip_chars"] = ["XX>X"]
    for name, loops in both.items():
        for loop in loops:
            yield name, loop.replace("X", "S")
            yield name, loop.replace("X", "U")
    for name in ("isdecimal", "isnumeric"):
        yield name, "U>?"
    for name in ("_center", "_ljust", "_rjust"):
        for loop in ("SlS>S", "SlU>S", "UlU>U", "UlS>U"):
            yield name, loop


DTYPES = {"l": np.int64, "p": np.intp, "?": np.bool}


def strings():
    """Calls of the string ufuncs with fixed-width strings.

    A call starts with `@ ufunc operands sizes`, where the operands are the
    characters of the dtypes, with `>` between inputs and outputs, and the sizes
    are the lengths of the strings, 0 for other operands.  There is a line with
    inputs and outputs for each element.  If the ufunc fails, there are only
    inputs, followed by the exception.

    `% ufunc operands lengths` checks the lengths NumPy chooses for the outputs,
    or the exception for an output that must be given or must not be given.
    """
    for ufunc, loop in fixed_width_loops():
        inputs, outputs = loop.split(">")
        for alphabet in rng.choice(len(ALPHABETS), 3, replace=False):
            alphabet = ALPHABETS[alphabet]
            if "S" in loop:
                alphabet = [c for c in alphabet if ord(c) < 256]
            yield from fixed_width_call(ufunc, inputs, outputs, alphabet)
    # Errors, some of which do not stop the loop.
    yield from fixed_width_call("index", "SSll", "p", "ab", [["ab", "b", 0, 2], ["ab", "x", 0, 2]])
    yield from fixed_width_call("rindex", "UUll", "p", "ab", [["ab", "b", 0, 1]])
    yield from fixed_width_call("_slice", "Uppp", "U", "ab", [["ab", 0, 2, 0]])
    yield from fixed_width_call("_partition_index", "SSl", "SSS", "ab", [["ab", "", 0]])
    yield from fixed_width_call("_rpartition_index", "UUl", "UUU", "ab", [["ab", "", 0]])
    yield from fixed_width_call("multiply", "Sl", "S", "ab", [["ab", MAX], ["ab", 2]])
    yield from fixed_width_call("multiply", "Ul", "U", "ab", [["ab", 2**62]])
    yield from fixed_width_call("_expandtabs_length", "Sl", "p", "ab", [["\t\t", 2**30]])
    yield from fixed_width_call("_expandtabs_length", "Ul", "p", "ab", [["\ta", MAX]])
    yield from fixed_width_call("_center", "SlU", "S", "ab", [["ab", 5, "\xe9"]])

    for ufunc, loop in fixed_width_loops():
        inputs, outputs = loop.split(">")
        if not set(outputs) & {"S", "U"}:
            continue
        lengths = [randint(1, 9) if c in "SU" else 0 for c in inputs]
        # The position of the separator has to be right.
        number = 0 if "partition" in ufunc else 1
        arrays = [
            np.ones(1, f"{c}{n}") if n else np.full(1, number, DTYPES[c])
            for c, n in zip(inputs, lengths)
        ]
        out = tuple(np.zeros(1, f"{c}20") for c in outputs)
        for kwargs in ({}, {"out": out}):
            try:
                result = getattr(um, ufunc)(*arrays, **kwargs)
                result = result if isinstance(result, tuple) else (result,)
                result = "> " + tokens(len_of(r) for r in result)
                if kwargs:
                    # Only tells the size of `out`.
                    continue
            except Exception as error:
                result = "! " + describe(error)
            given = [20 if kwargs else 0] * len(outputs)
            yield f"% {ufunc} {loop} {tokens(lengths + given)} {result}"
    for kind, size in ("S", 2**30), ("U", 2**28):
        a = np.broadcast_to(np.zeros(1, f"{kind}1"), 0)
        a = np.lib.stride_tricks.as_strided(a, (0,)).astype(f"{kind}{size}")
        try:
            result = "> " + token(len_of(um.add(a, a)))
        except Exception as error:
            result = "! " + describe(error)
        yield f"% add {kind}{kind}>{kind} {size} {size} 0 {result}"


def len_of(array):
    return array.itemsize // (4 if array.dtype.kind == "U" else 1)


def fixed_width_call(ufunc, inputs, outputs, alphabet, rows=None):
    count = 6
    max_len = pick([3, 6, 12])
    if rows is None:
        rows = [
            random_inputs(ufunc.replace("_index", ""), inputs, alphabet, max_len)
            for _ in range(count)
        ]
    # Trailing NULs are padding.
    rows = [[x.rstrip("\0") if isinstance(x, str) else x for x in row] for row in rows]
    if ufunc.endswith("partition_index"):
        rows = [row[:2] for row in rows]
        for row in rows:
            find = str.find if ufunc[1] == "p" else str.rfind
            row[1] = row[1] or ("" if len(rows) == 1 else "a")
            row.append(find(row[0], row[1]))
    if ufunc == "_replace":
        # The wrapper in Python limits the count to the number of matches.
        for row in rows:
            matches = row[0].count(row[1])
            row[3] = matches if row[3] < 0 else min(row[3], matches)

    arrays = []
    for kind, column in zip(inputs, zip(*rows)):
        if kind == "S":
            column = [x.encode("latin1") for x in column]
        if kind in "SU":
            size = max(1, *map(len, column))
            if ufunc not in ("_center", "_ljust", "_rjust") or arrays == []:
                size += randint(0, 3)
            arrays.append(np.array(column, f"{kind}{size}"))
        else:
            arrays.append(np.array(column, DTYPES[kind]))
    n = len(rows)
    lengths = [um.str_len(a) for a in arrays if a.dtype.kind in "SU"]
    widths = [a for a in arrays if a.dtype.kind not in "SU"]
    out = []
    for kind in outputs:
        if kind not in "SU":
            out.append(np.empty(n, DTYPES[kind]))
            continue
        if ufunc == "add":
            size = sum(len_of(a) for a in arrays)
        elif "strip" in ufunc or ufunc == "_slice":
            size = len_of(arrays[0])
        elif ufunc == "multiply":
            size = 4 * int(lengths[0].max())
        elif ufunc == "_replace":
            grown = lengths[0] + arrays[3] * (lengths[2] - lengths[1])
            size = int(grown.max())
        elif ufunc == "_expandtabs":
            size = int(um._expandtabs_length(*arrays).max())
        elif widths and "partition" not in ufunc:
            size = max(int(widths[0].max()), int(lengths[0].max()))
        else:
            size = int(max(x.max() for x in lengths))
        out.append(np.full(n, "?" * 40, f"{kind}{max(size, 1)}"))
    sizes = [len_of(a) if a.dtype.kind in "SU" else 0 for a in arrays + out]
    yield f"@ {ufunc} {inputs}>{outputs} {tokens(sizes)}"
    try:
        if ufunc == "_slice":
            out = [um._slice(*arrays)]
        else:
            getattr(um, ufunc)(*arrays, out=tuple(out))
    except Exception as error:
        for row in rows:
            yield tokens(row)
        yield "! " + describe(error)
        return
    for i, row in enumerate(rows):
        yield f"{tokens(row)} > {tokens(o[i] for o in out)}"


NAN = float("nan")


class Other:
    """A missing value that is neither a string nor like NaN."""


OTHER = Other()


def variable_width_loops():
    """The loops for StringDType with their operands."""
    for name in ("equal", "not_equal", "less", "less_equal", "greater", "greater_equal"):
        yield name, "TT>?"
    yield "isnan", "T>?"
    for name in "alpha decimal digit numeric space alnum title upper lower".split():
        yield "is" + name, "T>?"
    yield "str_len", "T>p"
    for name in ("minimum", "maximum", "add"):
        yield name, "TT>T"
    for loop in ("Tl>T", "lT>T", "TL>T", "LT>T"):
        yield "multiply", loop
    for name in ("find", "rfind", "index", "rindex", "count"):
        yield name, "TTll>p"
    for name in ("startswith", "endswith"):
        yield name, "TTll>?"
    for side in ("l", "r", ""):
        yield f"_{side}strip_whitespace", "T>T"
        yield f"_{side}strip_chars", "TT>T"
    yield "_replace", "TTTl>T"
    yield "_expandtabs", "Tl>T"
    for name in ("_center", "_ljust", "_rjust"):
        yield name, "TlT>T"
    yield "_zfill", "Tl>T"
    for name in ("_partition", "_rpartition"):
        yield name, "TT>TTT"
    yield "_slice", "Tppp>T"


def vstrings():
    """Calls of the string ufuncs with StringDType.

    A call starts with `@ ufunc operands null`, where null tells the kind of
    `na_object`: `unset`, `nan`, `other`, or a string.  The rest is the same as
    in strings.txt.
    """
    for ufunc, loop in variable_width_loops():
        inputs, outputs = loop.split(">")
        for null in ("unset", "nan", "other", "na", ""):
            if null == "" and ufunc not in ("equal", "add", "str_len"):
                continue
            alphabet = pick(ALPHABETS)
            max_len = pick([4, 8, 30])
            rows = [random_inputs(ufunc, inputs, alphabet, max_len) for _ in range(5)]
            if null != "unset":
                # One call where the strings are null in some rows, and one
                # call for each operand that is null, because it may fail.
                strings = [i for i, kind in enumerate(inputs) if kind == "T"]
                for k in strings:
                    row = random_inputs(ufunc, inputs, alphabet, max_len)
                    row[k] = None
                    yield from variable_width_call(ufunc, inputs, outputs, null, [row])
                null_row = random_inputs(ufunc, inputs, alphabet, max_len)
                for k in strings:
                    null_row[k] = None
                yield from variable_width_call(ufunc, inputs, outputs, null, [null_row])
            yield from variable_width_call(ufunc, inputs, outputs, null, rows)
    for ufunc, inputs, outputs, row in [
        ("index", "TTll", "p", ["ab", "x", 0, 2]),
        ("rindex", "TTll", "p", ["ab", "b", 0, 1]),
        ("_slice", "Tppp", "T", ["ab", 0, 2, 0]),
        ("_partition", "TT", "TTT", ["ab", ""]),
        ("_rpartition", "TT", "TTT", ["ab", ""]),
        ("multiply", "Tl", "T", ["ab", MAX]),
        ("multiply", "TL", "T", ["abc", 2**64 - 1]),
        ("_expandtabs", "Tl", "T", ["a\tb", 2**40]),
        ("_center", "TlT", "T", ["ab", MAX, "\u4e00"]),
        ("_rjust", "TlT", "T", ["ab", MAX, "\U0001f600"]),
        # An ASCII character after a longer one is not stripped.
        ("_strip_chars", "TT", "T", ["x\xe9abc\xe9x", "\xe9x"]),
        ("_strip_chars", "TT", "T", ["x\xe9abc\xe9x", "x\xe9"]),
    ]:
        yield from variable_width_call(ufunc, inputs, outputs, "unset", [row])


def variable_width_call(ufunc, inputs, outputs, null, rows):
    if ufunc in ("index", "rindex") and len(rows) > 1:
        rows = [row for row in rows if row[1] in row[0]]
    if null == "unset":
        dtype = np.dtypes.StringDType()
    else:
        na = {"nan": NAN, "other": OTHER}.get(null, null)
        dtype = np.dtypes.StringDType(na_object=na)
    arrays = []
    for kind, column in zip(inputs, zip(*rows)):
        if kind == "T":
            a = np.zeros(len(column), dtype)
            for i, x in enumerate(column):
                a[i] = na if x is None else x
            arrays.append(a)
        else:
            arrays.append(np.array(column, {"L": np.uint64}.get(kind) or DTYPES[kind]))
    shown = null if null in ("unset", "nan", "other") else quote(null)
    yield f"@ {ufunc} {inputs}>{outputs} {shown}"
    try:
        result = getattr(um, ufunc)(*arrays)
    except Exception as error:
        for row in rows:
            yield tokens(row)
        yield "! " + describe(error)
        return
    result = result if isinstance(result, tuple) else (result,)
    for i, row in enumerate(rows):
        values = [r[i] for r in result]
        if null in ("nan", "other"):
            values = [None if x is na or x != x else x for x in values]
        yield f"{tokens(row)} > {tokens(values)}"


def storage():
    """The bytes of StringDType elements after storing strings.

    `new n` starts with two arrays `a` and `b` of n elements, which do not share
    an allocator.  Then follow the operations `a pack i character size`,
    `a null i`, `a dup i j` within an array, and `a copy i` to the same index of
    the other array.  The result is the element that was written, in
    hexadecimal; the pointer of a string on the heap is replaced by zeros.
    """
    import ctypes

    def element(array, i):
        address = array.__array_interface__["data"][0] + 16 * i
        data = bytearray(ctypes.string_at(address, 16))
        if data[15] & 0xF0 == 0x70 and any(data[8:15]):
            data[:8] = bytes(8)
        return data.hex()

    sizes = [0, 1, 5, 15, 16, 17, 40, 41, 254, 255, 256, 257, 400, 1000]
    for _ in range(8):
        n = randint(1, 5)
        arrays = {
            name: np.zeros(n, np.dtypes.StringDType(na_object=NAN)) for name in "ab"
        }
        yield f"new {n}"
        for step in range(40):
            name = pick("ab")
            array = arrays[name]
            other = arrays["b" if name == "a" else "a"]
            i = randint(0, n)
            operation = pick(["pack"] * 5 + ["null", "copy", "dup"])
            if operation == "pack":
                c, size = pick("abcdef"), pick(sizes)
                array[i] = c * size
                yield f"{name} pack {i} {quote(c)} {size} > {element(array, i)}"
            elif operation == "null":
                array[i] = NAN
                yield f"{name} null {i} > {element(array, i)}"
            elif operation == "copy":
                other[i : i + 1] = array[i : i + 1]
                yield f"{name} copy {i} > {element(other, i)}"
            else:
                j = randint(0, n)
                if i != j:
                    array[j : j + 1] = array[i : i + 1]
                    yield f"{name} dup {i} {j} > {element(array, j)}"


class Generator:
    """The random numbers that the Rust test uses, too."""

    def __init__(self, seed):
        self.state = seed

    def below(self, limit):
        self.state = (self.state * 6364136223846793005 + 1442695040888963407) % 2**64
        return (self.state >> 33) % limit


def search():
    """Searches in long strings.

    The arguments are `kind seed n letters period noise start m changes`, from
    which the test computes the strings like the code below, and the results
    those of find, rfind and count.
    """
    for _ in range(260):
        kind = pick("SU")
        n = pick([40, 300, 2600, 6000, 31000])
        m = min(n, pick([2, 3, 5, 6, 7, 40, 99, 100, 101, 300, 700, 2500]))
        letters = pick([2, 2, 3, 26])
        period = min(n, pick([1, 2, 7, 60, 333, n]))
        noise = pick([0, 30, 300])
        start = randint(0, n - m + 1)
        changes = pick([0, 0, 1, 2])
        seed = randint(0, 2**32)
        generator = Generator(seed)
        haystack = [generator.below(letters) for _ in range(period)]
        for i in range(period, n):
            c = haystack[i - period]
            if noise and generator.below(noise) == 0:
                c = generator.below(letters)
            haystack.append(c)
        needle = haystack[start : start + m]
        for _ in range(changes):
            i = generator.below(m)
            needle[i] = generator.below(letters)
        # NumPy makes mistakes in long strings of dtype U, so the results are
        # those for the same characters with dtype S.
        a, b = (
            (np.array(x, np.uint8) + np.uint8(97)).view(f"S{len(x)}")
            for x in (haystack, needle)
        )
        result = [f(a, b, 0, MAX)[0] for f in (um.find, um.rfind, um.count)]
        yield (
            f"{kind} {seed} {n} {letters} {period} {noise} {start} {m} {changes}"
            f" > {tokens(result)}"
        )


NUMBERS = """
    nan -nan inf -Inf +infinity NaN iNf infinit na 1e400 -1e400 1e-400 1e 1e+ .5
    5. . - + +-1 --1 1_000 0x10 1.5.2 1e5.5 00012 -0 -0.0 1E5 1e0000000005
    9223372036854775807 9223372036854775808 -9223372036854775808
    -9223372036854775809 18446744073709551615 18446744073709551616 127 128 -128
    -129 255 256 32767 32768 -32769 65535 65536 2147483647 2147483648 -2147483649
    4294967295 4294967296 1+2j 1-2j (1+2j) (1+2j 1+2j) 3j 1+2 1+-2j 1e400+1j
    1+infj nan-nanj 1+2J 1+2i abc
""".split()


def random_number(kind, clean=False):
    if clean and kind in "?iu":
        return str(randint(0, 2 if kind == "?" else 120))
    if not clean and randint(0, 4) == 0:
        return pick(NUMBERS)
    if kind in "SU":
        return random_text("ab1\xe9\u4e00 ", 5)
    if kind in "?iu" or randint(0, 3) == 0:
        return str(randint(-20, 130))
    if kind == "c" and randint(0, 2):
        a, b = randint(-9, 9) / 4, randint(1, 9) / 8
        return f"{a}+{b}j"
    return repr(round(float(rng.normal() * 10.0 ** randint(-9, 9)), 12))


class File:
    def __init__(self, chunks):
        self.chunks = iter(chunks)

    def read(self, size):
        return next(self.chunks, "")


READ_DTYPES = """
    ? i1 i2 i4 i8 u1 u2 u4 u8 f4 f8 f8 f8 c8 c16 >i2 >i8 >u4 >f4 >f8 >c16 S1 S5
    U1 U5 >U3 i8,f8 f8,S3,c16 i4,U2,?
""".split()

Case = collections.namedtuple(
    "Case",
    "dtype chunks delimiter quote comment imaginary_unit usecols skiplines max_rows"
    " filelike",
    defaults=[",", '"', "#", "j", None, 0, -1, True],
)


def textread():
    """Texts and the arrays or exceptions that reading them gives.

    `@ dtype delimiter quote comment imaginary_unit usecols skiplines max_rows
    filelike` starts a case.  The dtype is that of `np.dtype`; if it is
    structured, the fields are packed.  Then come the lines or pieces of the
    file, the shape after `>`, and the rows of the array.
    """
    fixed = [
        Case("f8", ["1,2\n3,4\n"]),
        Case("f8", [""]),
        Case("f8", ["# only a comment\n\n"]),
        Case("i4", ["1,2\n3,x\n"]),
        Case("i4", ["1,2\n3,4,5\n"]),
        Case("i4", ["1,2\n\n#\n3\n"]),
        Case("i4", ["1 2\n 3  4 \n\n"], None),
        Case("f8", ["1,2,3\n4,5,6\n"], usecols=[2, 0]),
        Case("f8", ["1,2,3\n4,5,6\n"], usecols=[-1]),
        Case("f8", ["1,2,3\n4,5,6\n"], usecols=[3]),
        Case("f8", ["1,2,3\n4,5\n"], usecols=[-3]),
        Case("f8", ["1,2,3\n4,5\n"], usecols=[0, -1]),
        Case("i4,f8", ["1,2,3\n"]),
        Case("i4,f8", ["1,2,3\n"], usecols=[0]),
        Case("i4,f8", ["1,2,3\n"], usecols=[0, 2]),
        Case("U5", ['"a,b",\'c\'\r\n"d""e","f\ng"\n']),
        Case("U5", ['"a" b,"c"d\n']),
        Case("U5", ['"a\n', "b,c\n", 'd"\n'], filelike=False),
        Case("U5", ["a\nb\n", "c\n"], filelike=False),
        Case("U5", ["a\n\n"], filelike=False),
        Case("U5", ["a", "b\r", "c\r\n", "", "d"], filelike=False),
        Case("S3", ["ab,\xe9\n", "\u4e00,x\n"]),
        Case("f8", ["1,2\n"] * 5, skiplines=2, max_rows=2),
        Case("f8", ["1,2\n"] * 2, skiplines=3),
        Case("f8", ["1,2\r", "\n3,4\r"]),
        Case("f8", ["1,2\n"], delimiter="\n"),
        Case("f8", ["1,2\n"], quote=","),
        Case("f8", ["1#2\n"], delimiter="#"),
        Case("U4", ["\U0001f600,\u03b1x\u03b1y\n"], delimiter="\u03b1"),
        Case("c16", ["1+2i,(3-4i)\n"], imaginary_unit="i"),
        Case("f8", ["\u0661\n"]),
        Case("f8", ["1\x00\n"]),
        Case("i8", ["1.5\n"]),
        Case("u1", ["-1\n"]),
    ]
    for case in fixed:
        yield from read_case(case)
    for _ in range(220):
        yield from read_case(random_case())


def random_case():
    dtype = pick(READ_DTYPES)
    kinds = [np.dtype(d).kind.replace("b", "?") for d in dtype.split(",")]
    clean = randint(0, 3) > 0
    columns = len(kinds) if len(kinds) > 1 else randint(1, 4)
    delimiter = pick([",", ",", None, ";", "\t", "a", "\u2003"])
    quote_char = pick(['"', '"', None, "'"])
    comment = pick(["#", "#", None, "%"])
    lines = []
    for _ in range(randint(0, 5)):
        if randint(0, 10) == 0:
            lines.append(pick(["", " ", "\t", (comment or "#") + "x,1"]))
            continue
        fields = []
        for i in range(columns if clean or randint(0, 12) else randint(1, 5)):
            field = random_number(kinds[i % len(kinds)], clean)
            if quote_char and randint(0, 5) == 0:
                field = quote_char + field.replace("b", quote_char * 2) + quote_char
            if delimiter and randint(0, 6) == 0:
                space = " " if delimiter == "\t" else pick([" ", "\t", "\x85"])
                field = space + field + pick(["", " "])
            fields.append(field)
        line = (delimiter or pick([" ", "\t", "  "])).join(fields)
        if randint(0, 12) == 0:
            line += (comment or "#") + "c"
        lines.append(line)
    newline = pick(["\n", "\n", "\r\n", "\r"])
    filelike = randint(0, 3) > 0
    if filelike:
        text = newline.join(lines) + pick(["", newline])
        cuts = sorted(randint(0, len(text) + 1) for _ in range(pick([0, 0, 1, 3])))
        chunks = [text[i:j] for i, j in zip([0] + cuts, cuts + [len(text)]) if i < j]
    else:
        end = pick(["", newline])
        chunks = [line + end for line in lines]
    usecols = None
    if randint(0, 5) == 0:
        usecols = [randint(-columns, columns) for _ in range(randint(1, 4))]
        if len(kinds) > 1:
            usecols = (usecols * 3)[: len(kinds)]
    return Case(
        dtype,
        chunks,
        delimiter,
        quote_char,
        comment,
        pick(["j", "j", "j", "i"]),
        usecols,
        randint(1, 3) if randint(0, 6) == 0 else 0,
        randint(0, 4) if randint(0, 6) == 0 else -1,
        filelike,
    )


def read_case(case):
    usecols = "-" if case.usecols is None else ",".join(map(str, case.usecols))
    yield (
        f"@ {case.dtype} {tokens([case.delimiter, case.quote, case.comment])}"
        f" {token(case.imaginary_unit)} {usecols} {case.skiplines} {case.max_rows}"
        f" {token(case.filelike)}"
    )
    for chunk in case.chunks:
        yield token(chunk)
    try:
        result = mu._load_from_filelike(
            File(case.chunks) if case.filelike else iter(case.chunks),
            delimiter=case.delimiter,
            comment=case.comment,
            quote=case.quote,
            imaginary_unit=case.imaginary_unit,
            usecols=case.usecols,
            skiplines=case.skiplines,
            max_rows=case.max_rows,
            dtype=np.dtype(case.dtype),
            filelike=case.filelike,
        )
    except Exception as error:
        yield "! " + describe(error)
        return
    if result.dtype.names is None:
        yield f"> {tokens(result.shape)}"
        for row in result:
            yield tokens(row)
    else:
        yield f"> {len(result)} {len(result.dtype.names)}"
        for row in result:
            yield tokens(row[name] for name in result.dtype.names)


def scan():
    """`np.fromstring` and `np.fromfile` with a separator.

    The arguments are the dtype, count, separator and text.  The results are the
    elements that were read, followed by `@` and the position of the file after
    `np.fromfile`; `!` stands for an exception.  Lines starting with `S` are for
    `np.fromstring`, those with `F` for `np.fromfile`.
    """
    import tempfile
    import warnings

    warnings.simplefilter("error")
    separators = [" ", " ", ",", ",", "; ", " ,", "\t", "ab", " a  b ", "1", "-", "\n,\t"]
    cases = [
        ("d", -1, " ", ""),
        ("d", -1, ",", ""),
        ("d", -1, ",", " "),
        ("d", -1, ",", "1,2,"),
        ("d", -1, ",", "1,2, "),
        ("d", -1, ",", "1 , 2,3 "),
        ("d", -1, " ", " 1  2\n3\t"),
        ("d", 2, " ", "1 2 3"),
        ("d", 5, " ", "1 2 3"),
        ("d", 0, " ", "1 2 3"),
        ("l", -1, " ", "1 2.5 3"),
        ("l", -1, " ", "abc"),
        ("D", -1, " ", "1+2j 3j 4-5 1+2 1+j"),
        ("F", -1, ",", "1+2j,3 ,inf+nanj"),
        ("?", -1, " ", "0 1 2 -1"),
        ("b", -1, " ", "127 128 -129 300"),
        ("Q", -1, " ", "18446744073709551615 -1 18446744073709551616"),
        ("e", -1, " ", "65519 65520 1e-8 0.1 -0 nan"),
        ("d", -1, " ", "nan(12) -inf Infinity infin 1"),
        ("f", -1, " ", "0.1 1e39 1e-46"),
        ("g", -1, ",", " "),
        ("g", -1, " ", "0x10 -0X1.8p3 0x.fP-2 0x1.fffffffffffff8 0x1p20000 1.5"),
        ("g", -1, " ", "nan(1) -inf 1e5"),
        ("g", -1, " ", "0x1 0x1p"),
    ]
    for code in "?bBhHiIlLqQefdgFD":
        for _ in range(9):
            kind = np.dtype(code).kind.replace("b", "?")
            clean = randint(0, 3) > 0
            separator = pick(separators)
            text = ""
            for i in range(randint(0, 6)):
                number = random_number(kind, clean)
                between = separator if randint(0, 12) else pick(["", " ", "x"])
                text += (between if i else "") + number + pick(["", "", " ", "\n"])
            cases.append((code, pick([-1, -1, -1, 0, 1, 3]), separator, text))
    with tempfile.TemporaryFile() as file:
        for code, count, separator, text in cases:
            data = text.encode("latin1")
            arguments = f"{code} {count} {quote(separator)} {quote(text)}"
            found = None
            for source in "FS":
                position = []
                try:
                    if source == "F":
                        file.seek(0)
                        file.truncate()
                        file.write(data)
                        file.flush()
                        file.seek(0)
                        result = np.fromfile(file, code, count, sep=separator)
                        position = [f"@{file.tell()}"]
                        found = len(result)
                    else:
                        result = np.fromstring(data, code, count, sep=separator)
                        if count >= 0:
                            # Elements that were not found are not initialised,
                            # and only the file knows how many there are.
                            if found is None:
                                continue
                            result = result[:found]
                except Exception as error:
                    yield f"{source} {arguments} ! {describe(error)}"
                    continue
                yield " ".join([source, arguments, ">", *map(token, result), *position])


FILES = {
    f.__name__: f for f in (strings, vstrings, storage, search, textread, scan)
}


def main():
    directory = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(directory, exist_ok=True)
    for name in sys.argv[1:] or FILES:
        global rng
        rng = np.random.default_rng(20250503)
        path = os.path.join(directory, name + ".txt")
        with open(path, "w", encoding="ascii", newline="\n") as file:
            for line in FILES[name]():
                file.write(line + "\n")
        print(path, os.path.getsize(path))


if __name__ == "__main__":
    main()
