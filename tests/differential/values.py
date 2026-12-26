"""Random pieces of source code: dtypes, shapes, arrays with all kinds of layouts, scalars.

Every function takes a ``random.Random`` and returns text. The arrays are small, because
differences are at boundaries: of types, of vectors and blocks, and of dimensions.
"""

import math

BOOL = ["?"]
SIGNED = ["i1", "i2", "i4", "i8"]
UNSIGNED = ["u1", "u2", "u4", "u8"]
INTEGERS = SIGNED + UNSIGNED
FLOATS = ["f2", "f4", "f8"]
COMPLEX = ["c8", "c16"]
NUMBERS = BOOL + INTEGERS + FLOATS + COMPLEX
TIMES = ["M8[D]", "M8[s]", "M8[ns]", "M8[M]", "M8[3h]", "m8[D]", "m8[s]", "m8[us]", "m8[Y]", "m8"]
STRINGS = ["S1", "S3", "S7", "U1", "U2", "U5"]
# The arguments of StringDType, and the missing value that goes with them.
STRING_DTYPES = {
    "": None,
    "coerce=False": None,
    "na_object=None": "None",
    "na_object=np.nan": "np.nan",
    "na_object='na'": "'na'",
}
STRUCTS = [
    "i4,f8",
    [("a", "u1"), ("b", "<f8")],
    [("x", "i2", (2,)), ("y", ">f4")],
    [("p", [("q", "i4"), ("r", "S2")]), ("s", "?")],
]
OTHERS = ["O", "V4", *TIMES, *STRINGS]

# Integers next to the limits of the types.
EDGES = sorted(
    {0, 1, 2, 3, 7, 10, 100}
    | {s * (1 << b) + d for b in (7, 8, 15, 16, 31, 32, 63, 64) for d in (-1, 0, 1) for s in (1, -1)}
    | {10**20, -(10**20)}
)
FLOAT_EDGES = [
    "0.0", "-0.0", "1.0", "-1.0", "0.5", "1.5", "2.5", "-2.5", "3.0", "0.1", "1e-3", "100.0",
    "1e10", "-1e10", "65504.0", "65520.0", "3e38", "1e39", "1e300", "-1e300", "1e-40", "5e-324",
    "2.0**53", "2.0**63", "-2.0**63", "2.0**64", "np.inf", "-np.inf", "np.nan", "np.pi",
]  # fmt: skip
WORDS = ["", "a", "b", "ab", "abc", " x ", "Hello", "é", "ß", "日本", "0", "12", "-3", "1.5", "nan", "True", "a b", "xyzzy"]


def mostly(rng, usual, unusual, rate=0.1):
    """One of the usual texts, or sometimes an unusual one, which is often an error."""
    return rng.choice(unusual if rng.random() < rate else usual)


def dtype(rng, choices=NUMBERS, swapped=0.1):
    """The value of a dtype argument, as source code."""
    chosen = rng.choice(choices)
    if isinstance(chosen, str) and rng.random() < swapped and chosen[0] in "iufcMmU":
        chosen = ">" + chosen
    return repr(chosen)


def shape(rng, ndim=None, largest=4):
    """A tuple. Most dimensions are small, some are 0 or 1, a few are longer than a vector."""
    if ndim is None:
        ndim = rng.choice([0, 1, 1, 1, 2, 2, 2, 3, 3, 4])
    lengths = [1, *range(1, largest + 1)] * 3 + [0]
    if ndim == 1:
        lengths += [5, 8, 9, 16, 17, 33]
    return tuple(rng.choice(lengths) for _ in range(ndim))


def broadcastable(rng, shape):
    """A shape that can be broadcast to another one."""
    kept = shape[rng.randint(0, len(shape)) :] if rng.random() < 0.4 else shape
    return tuple(1 if rng.random() < 0.25 else n for n in kept)


def element(rng, dtype):
    """The value of an element of a dtype, as source code.

    The dtype is text like ``i4`` or ``i4,f8``, or a list of fields.
    """
    if isinstance(dtype, str) and "," in dtype:
        dtype = [("", part) for part in dtype.split(",")]
    if isinstance(dtype, list):
        fields = [nested(rng, (field[2:] or [()])[0], lambda: element(rng, field[1])) for field in dtype]
        return f"({', '.join(fields)},)"
    code = dtype.lstrip("<>=|")
    kind = code[0]
    if kind == "?":
        return rng.choice(["True", "False"])
    if kind in "iu":
        bits = 8 * int(code[1:])
        low, high = (-(1 << bits - 1), (1 << bits - 1) - 1) if kind == "i" else (0, (1 << bits) - 1)
        if rng.random() < 0.6:
            return str(rng.randint(max(low, -9), 9))
        return str(rng.choice([e for e in EDGES if low <= e <= high]))
    if kind == "f":
        return rng.choice(FLOAT_EDGES) if rng.random() < 0.5 else repr(round(rng.uniform(-9, 9), 2))
    if kind == "c":
        return f"complex({element(rng, 'f8')}, {element(rng, 'f8')})"
    if kind == "M":
        return repr(rng.choice(["1970-01-01", "2000-02-29", "1969-12-31T23", "2024-06-15T12:34:56", "NaT", "0001-01-01"]))
    if kind == "m":
        return rng.choice(["'NaT'", "0", "1", "-1", "7", str(rng.randint(-10000, 10000))])
    if kind == "S":
        return repr(rng.choice([w for w in WORDS if w.isascii()]).encode())
    if kind in "UT":
        return repr(rng.choice(WORDS))
    if kind == "O":
        return rng.choice(["1", "None", "'a'", "2.5", "[1]", "(1, 2)", "10**30", "True"])
    if kind == "V":
        return repr(bytes(rng.randrange(256) for _ in range(int(code[1:]))))
    raise ValueError(f"no elements for {dtype}")


def nested(rng, shape, element):
    """Nested lists with results of a function."""
    if not shape:
        return element()
    return "[" + ", ".join(nested(rng, shape[1:], element) for _ in range(shape[0])) + "]"


def array(rng, dtype, shape, layout=0.6, writeable=False):
    """An array with random elements and maybe an unusual layout.

    The dtype is text like ``i4`` without quotation marks, or a list of fields.
    """
    size = math.prod(shape)
    if isinstance(dtype, list) or "," in dtype:
        if size > 12 or 0 in shape or rng.random() < 0.2:
            text = f"np.zeros({shape}, {dtype!r})"
        else:
            text = f"np.array({nested(rng, shape, lambda: element(rng, dtype))}, {dtype!r})"
        return laid_out(rng, text, shape, layout, writeable=writeable)
    if size > 40 or (size > 6 and rng.random() < 0.3 and dtype.lstrip("<>=|")[0] in "iufcmM"):
        text = f"np.arange({size}).reshape({shape}).astype({dtype!r})"
    else:
        data = nested(rng, shape, lambda: element(rng, dtype))
        text = f"np.array({data}, dtype={dtype!r})"
        if 0 in shape:
            text = f"np.zeros({shape}, dtype={dtype!r})"
    return laid_out(rng, text, shape, layout, dtype != "T", writeable)


def strings(rng, shape, layout=0.6, writeable=False):
    """An array of a StringDType, maybe with missing values."""
    arguments = rng.choice(list(STRING_DTYPES))
    missing = STRING_DTYPES[arguments]
    dtype = f"np.dtypes.StringDType({arguments})"
    if 0 in shape:
        return f"np.zeros({shape}, dtype={dtype})"
    words = [*WORDS, "a string that is longer than others", *([missing] * 4 if missing else [])]
    data = nested(rng, shape, lambda: w if (w := rng.choice(words)) == missing else repr(w))
    return laid_out(rng, f"np.array({data}, dtype={dtype})", shape, layout, False, writeable)


def objects(rng, shape, layout=0.6, writeable=False):
    """An object array. Most have elements that one can calculate with."""
    if 0 in shape:
        return f"np.zeros({shape}, dtype='O')"
    elements = rng.choice(
        [
            ["0", "1", "2", "-3", "7"],
            ["1", "-2", "2.5", "10**30", "True"],
            ["1.5", "-0.0", "0.25", "np.inf", "np.nan"],
            ["1", "2.5", "1j", "np.int8(3)", "np.float32(0.5)"],
            ["'a'", "'b'", "'ab'", "''"],
            ["1", "None", "'a'", "2.5", "[1]", "(1, 2)", "b'x'"],
        ]
    )
    if "[1]" in elements:
        # Sequences have to become elements, not dimensions.
        data = ", ".join(rng.choice(elements) for _ in range(math.prod(shape)))
        text = f"np.fromiter([{data}], dtype='O').reshape({shape})"
    else:
        text = f"np.array({nested(rng, shape, lambda: rng.choice(elements))}, dtype='O')"
    return laid_out(rng, text, shape, layout, writeable=writeable)


def exponents(rng, shape):
    """An object array of small numbers, whose powers do not fill the memory."""
    return f"np.array({nested(rng, shape, lambda: str(rng.randint(-2, 5)))}, dtype='O').reshape({shape})"


def any_array(rng, dtype, shape, layout=0.6, writeable=False):
    """Like `array`, but also for ``T``, a StringDType, and with better objects."""
    if dtype in ["O", "T"]:
        make = objects if dtype == "O" else strings
        return make(rng, shape, layout, writeable)
    return array(rng, swapped(rng, dtype, 0.08), shape, layout, writeable)


def laid_out(rng, text, shape, probability=0.6, bytewise=True, writeable=False):
    """The same array, maybe with another layout in memory. The shape stays the same.

    Without `bytewise`, the dtype is one that cannot be used with memory from elsewhere.
    """
    if rng.random() >= probability:
        return text
    ndim = len(shape)
    choices = ["copy", "unaligned"] if bytewise else ["copy"]
    if ndim >= 1:
        choices += ["reversed", "strided"]
    if not writeable:
        choices.append("readonly")
        if ndim >= 1:
            choices.append("broadcast")
    if ndim >= 2:
        choices += ["fortran", "transposed", "moved"]
    chosen = rng.choice(choices)
    if chosen == "unaligned":
        return f"unaligned({text})"
    if chosen == "readonly":
        return f"readonly({text})"
    if chosen == "copy":
        return f"{text}.copy()"
    if chosen == "reversed":
        axis = rng.randrange(ndim)
        return f"np.flip({text}, {axis})"
    if chosen == "strided":
        axis = rng.randrange(ndim)
        return f"np.repeat({text}, 2, axis={axis})[{':, ' * axis}::2]"
    if chosen == "broadcast":
        axis = rng.randrange(ndim)
        if shape[axis] == 0:
            return text
        return f"np.broadcast_to({text}[{':, ' * axis}:1], {shape})"
    if chosen == "fortran":
        return f"np.asfortranarray({text})"
    order = list(range(ndim))
    rng.shuffle(order)
    if chosen == "transposed":
        return f"{text}.transpose({order}).copy().transpose({[order.index(i) for i in range(ndim)]})"
    return f"np.moveaxis(np.moveaxis({text}, 0, -1).copy(), -1, 0)"


def number_like(rng, dtype):
    """A Python number or a scalar that suits an array of the dtype."""
    code = dtype.lstrip("<>=|")
    if code in NAMES and rng.random() < 0.3:
        return scalar(rng, [code])
    if code[0] in "iuf" and rng.random() < 0.7:
        return str(rng.randint(-9 if code[0] != "u" else 0, 9))
    if code[0] in "?iufc":
        return element(rng, code)
    if code[0] in "Mm":
        name = "datetime64" if code[0] == "M" else "timedelta64"
        text = element(rng, code)
        return f"np.{name}({text}{', ' + repr(code[3:-1]) if '[' in code else ''})"
    return element(rng, code) if code[0] in "SUV" else number(rng)


def number(rng):
    """A Python number or a scalar of the package."""
    chosen = rng.random()
    if chosen < 0.4:
        return str(rng.randint(-9, 9))
    if chosen < 0.55:
        return str(rng.choice(EDGES))
    if chosen < 0.7:
        return rng.choice(FLOAT_EDGES)
    if chosen < 0.78:
        return rng.choice(["True", "False"])
    if chosen < 0.85:
        return rng.choice(["1j", "2+0j", "complex(np.nan, 1)", "-1.5+2.5j"])
    return scalar(rng)


NAMES = {
    "?": "bool", "i1": "int8", "i2": "int16", "i4": "int32", "i8": "int64",
    "u1": "uint8", "u2": "uint16", "u4": "uint32", "u8": "uint64",
    "f2": "float16", "f4": "float32", "f8": "float64", "c8": "complex64", "c16": "complex128",
}  # fmt: skip


def scalar(rng, choices=NUMBERS):
    """A scalar of the package, such as ``np.int8(3)``."""
    code = rng.choice([c for c in choices if c in NAMES])
    return f"np.{NAMES[code]}({element(rng, code)})"


OTHER_SCALARS = [
    "np.datetime64('2000-02-29')", "np.datetime64('1969-12-31T23:59:59.5')", "np.datetime64('NaT')",
    "np.datetime64('2000', 'Y')", "np.timedelta64(5, 's')", "np.timedelta64(-3, 'D')",
    "np.timedelta64('NaT', 'h')", "np.timedelta64(7)", "np.timedelta64(2, 'Y')", "np.timedelta64(0, 'ns')",
    "np.str_('ab')", "np.str_('12')", "np.str_('')", "np.str_('日本')", "np.bytes_(b'ab')",
    "np.bytes_(b'1.5')", "np.bytes_(b'')", "np.void(b'abc')", "np.void(3)",
    "np.zeros((), 'i4,f8')[()]", "np.array((1, 2.5), [('a', 'u1'), ('b', '>f8')])[()]",
]  # fmt: skip


def any_scalar(rng):
    """A scalar of the package, of which many are no numbers."""
    return rng.choice(OTHER_SCALARS) if rng.random() < 0.7 else scalar(rng)


def axis(rng, ndim, none=0.2, several=0.2, wrong=0.03):
    """An axis argument: a number, a tuple, None, or something that is out of bounds."""
    if rng.random() < none:
        return "None"
    if ndim == 0 or rng.random() < wrong:
        return str(rng.randint(-ndim - 2, ndim + 1))
    if ndim > 1 and rng.random() < several:
        axes = rng.sample(range(ndim), rng.randint(1, ndim))
        return str(tuple(a - ndim if rng.random() < 0.2 else a for a in axes))
    return str(rng.randrange(-ndim, ndim))


def keywords(rng, **choices):
    """Keyword arguments, each with the given probability: ``name=(probability, text)``."""
    return shuffled(rng, chosen(rng, **choices))


def chosen(rng, **choices):
    """Keyword arguments like those of `keywords`, but as a dict."""
    return {name: text for name, (p, text) in choices.items() if rng.random() < p}


def shuffled(rng, arguments):
    """The source code for a dict with keyword arguments, in any order, after a comma."""
    items = list(arguments.items())
    rng.shuffle(items)
    return "".join(f", {name}={text}" for name, text in items)


def swapped(rng, dtype, probability=0.2):
    """The same dtype, maybe with the other byte order. Dtypes are like those of `array`."""
    if isinstance(dtype, str) and rng.random() < probability and "," not in dtype:
        if dtype[0] in "iufcmMU" and dtype not in ("i1", "u1"):
            return ">" + dtype
    return dtype


def order(rng, wrong=0.1):
    """The value of an argument for the order of elements in memory."""
    if rng.random() < wrong:
        return rng.choice(["'X'", "''", "'CF'", "b'C'", "0", "1.5", "True", "'k'", "'f'", "None"])
    return repr(rng.choice("CFAK"))


def factors(rng, size):
    """A shape with a number of elements."""
    lengths = []
    while size > 1 and rng.random() < 0.7:
        lengths.append(rng.choice([n for n in range(1, size + 1) if size % n == 0]))
        size //= lengths[-1]
    if size != 1 or rng.random() < 0.3:
        lengths.append(size)
    rng.shuffle(lengths)
    return tuple(lengths)


def integer(rng, n):
    """An integer as a number, or as something else that has an ``__index__``."""
    if rng.random() < 0.75:
        return str(n)
    chosen = [f"np.int64({n})", f"np.array({n})", f"np.intp({n})", f"np.array({n}, 'i2')", f"Index({n})"]
    if n >= 0:
        chosen += [f"np.uint8({n})", f"np.array({n}, 'u8')"]
    if n in (0, 1):
        chosen += [str(bool(n)), f"np.bool({n})"]
    return rng.choice(chosen)


# What a function hardly expects.
ODD = [
    "None", "()", "[]", "''", "'abc'", "b'x'", "1.5", "-1", "0", "2**31", "-2**63", "2**63", "10**30",
    "True", "np.True_", "np.int8(1)", "np.float64(2)", "np.array(1)", "np.array([1])", "np.array([1, 2])",
    "np.array(1.5)", "np.array(None)", "np.zeros(0)", "np.nan", "1j", "{}", "{1}", "slice(None)", "...",
    "np.ndarray", "int", "'i4'", "(0,)", "(0, 1)", "[1.5]", "object()", "range(2)", "np.dtype('i4')",
]  # fmt: skip


def odd(rng):
    """A value of the wrong type or outside of the bounds, for almost any argument."""
    return rng.choice(ODD)


def maybe_odd(rng, text, probability=0.03):
    """The text of an argument, or rarely something odd in its place."""
    return odd(rng) if rng.random() < probability else text


def call(rng, function, order, wrong=0.02, **given):
    """A call with some arguments by position and the others by name.

    ``order`` has the names of the parameters. Now and then there is an argument too many.
    """
    positional = []
    for name in order.split():
        if name not in given or rng.random() < 0.1:
            break
        positional.append(given.pop(name))
    named = [f"{name}={text}" for name, text in given.items()]
    rng.shuffle(named)
    if rng.random() < wrong:
        positional.append("3") if rng.random() < 0.5 else named.append("wrong=1")
    return f"{function}({', '.join(positional + named)})"


# Text ------------------------------------------------------------------------

# Characters that functions treat differently: white space (also what only str.isspace
# knows), letters whose other case has more characters or depends on the context, digits
# that are decimal and others, characters outside of the BMP, combining ones, and NUL.
SPACES = " \t\n\r\x0b\x0c\x1c\x1f\x85\xa0\u2003\u2028\u3000"
LETTERS = "aAbBzZ\u00e9\u00c9\u00df\u0130\u0131\u0149\u01c5\u03a3\u03c3\u03c2\u0301\ufb01\u65e5\U00010400"
DIGITS = "0179\u00b2\u00bd\u0663\u2167\u3007\U0001d7d8"
SIGNS = "+-._%/\\'\"{}()\U0001f600"


def text(rng, ascii=False):
    """A string (not source code). Many are short, some do not fit into a StringDType element."""
    if rng.random() < 0.3:
        words = [w for w in WORDS if w.isascii()] if ascii else WORDS
        return rng.choice(words)
    alphabet = rng.choice(
        ["ab", "aA b", "a b\t\n", "a\0", "Aa1", SPACES + "a", LETTERS, LETTERS + " ", DIGITS,
         DIGITS + SIGNS + LETTERS + SPACES + "\0"]
    )  # fmt: skip
    if ascii:
        alphabet = [c for c in alphabet if ord(c) < 128]
    few = [rng.choice(alphabet) for _ in range(rng.choice([1, 2, 3, 8]))]
    length = rng.choice([0, 1, 1, 2, 2, 3, 3, 4, 5, 6, 8, 15, 16, 17, 40])
    return "".join(rng.choice(few) for _ in range(length))


def data(rng):
    """A bytes object (not source code)."""
    if rng.random() < 0.9:
        return text(rng, ascii=True).encode()
    return bytes(rng.choice(b"a \x00\x80\xa0\xe9\xff") for _ in range(rng.randint(0, 5)))
