"""Random pieces of source code: dtypes, shapes, arrays with all kinds of layouts, scalars.

Every function takes a ``random.Random`` and returns text. The arrays are small, because
differences are at boundaries: of types, of vectors and blocks, and of dimensions.
"""

import io
import math
import tokenize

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

# Every type character apart from those of long doubles, and every name of a type.
TYPE_CODES = list("?bhilqnpBHILQNPefdFDSUVOMmcT")
TYPE_NAMES = """
    bool bool_ int8 int16 int32 int64 uint8 uint16 uint32 uint64 byte ubyte short ushort intc
    uintc long ulong longlong ulonglong intp uintp int int_ uint half single double float float16
    float32 float64 csingle cdouble complex complex64 complex128 object object_ bytes bytes_ str
    str_ unicode void datetime64 timedelta64 datetime64[ns] timedelta64[7D]
""".split()
WRONG_NAMES = "int0 bool8 str0 Float64 integer generic string a5 b8 i3 f1 c4 S-1 O2 M4 T8 x".split()
PYTHON_TYPES = "int float complex bool str bytes object memoryview".split()
OTHER_TYPES = "list dict tuple type(None) slice range bytearray type np.ndarray np.dtype".split()
NUMPY_TYPES = """
    bool_ int8 uint16 int32 int64 longlong ulonglong intp float16 float32 float64 complex64
    complex128 object_ bytes_ str_ void datetime64 timedelta64 record
""".split()
ABSTRACT_TYPES = "generic number integer signedinteger unsignedinteger inexact floating complexfloating flexible character".split()
DTYPE_CLASSES = """
    BoolDType Int8DType ByteDType UInt16DType Int32DType LongDType LongLongDType UInt64DType
    Float16DType Float32DType Float64DType Complex64DType Complex128DType ObjectDType BytesDType
    StrDType VoidDType DateTime64DType TimeDelta64DType StringDType
""".split()


def mostly(rng, usual, unusual, rate=0.1):
    """One of the usual texts, or sometimes an unusual one, which is often an error."""
    return rng.choice(unusual if rng.random() < rate else usual)


def dtype(rng, choices=NUMBERS, swapped=0.1):
    """The value of a dtype argument, as source code."""
    chosen = rng.choice(choices)
    if isinstance(chosen, str) and rng.random() < swapped and chosen[0] in "iufcMmU":
        chosen = ">" + chosen
    return repr(chosen)


def garbled(rng, text, letters="0123456789,.()[]<>|=-+/ iufSUVMmxe\n"):
    """Text with a typing error: a character is missing, doubled, replaced or added."""
    i = rng.randint(0, len(text))
    letter = rng.choice([rng.choice(letters), rng.choice(text or " ")])
    return text[:i] + rng.choice([letter, "", letter]) + text[i + rng.randint(0, 1) :]


def type_string(rng, wrong=0.06):
    """Text that describes one type, such as ``<i4``, ``float`` or ``M8[3h]``."""
    chosen = rng.random()
    if chosen < 0.2:
        text = rng.choice(TYPE_CODES)
    elif chosen < 0.35:
        return rng.choice(TYPE_NAMES if rng.random() > wrong else WRONG_NAMES)
    else:
        text = rng.choice([*NUMBERS, *OTHERS, "b1", "O8", "S0", "U0", "V0", "V1", "M8[25us]"] if chosen < 0.95 else TIMES)
    text = rng.choice(["", "", "", "<", ">", "=", "|"]) + text
    return garbled(rng, text) if rng.random() < wrong else text


def comma_string(rng, wrong=0.06, empty=True):
    """Text that describes several fields or a subarray, such as ``(2,3)i4, f8``."""
    repeats = ["", "", "", "1", "2", "3", "()", "(2,3)", "(2,)", "(3)", "( 1 , 2 )"]
    if empty:
        repeats += ["0", "(2,0)"]
    if rng.random() < wrong:
        repeats = ["-1", "(2,-1)", "(a)", "2.5", "(2", "[2]", "99999999999", "((2,),)"]
    parts = [rng.choice(repeats) + type_string(rng, wrong / 2) for _ in range(rng.randint(1, 3))]
    text = rng.choice([",", ", ", " , "]).join(parts) + rng.choice(["", "", "", ",", " "])
    return garbled(rng, text) if rng.random() < wrong / 2 else text


def description(rng, depth=0, wrong=0.06, empty=True):
    """Something that `np.dtype` accepts, as source code. Subarrays can be `empty`."""
    chosen = rng.random()
    if depth > 1:
        chosen *= 0.62
    if chosen < 0.34:
        return repr(type_string(rng, wrong))
    if chosen < 0.4:
        return rng.choice(PYTHON_TYPES if rng.random() > wrong else OTHER_TYPES)
    if chosen < 0.5:
        return "np." + rng.choice(NUMPY_TYPES if rng.random() > wrong else ABSTRACT_TYPES)
    if chosen < 0.54:
        return f"np.dtype({description(rng, depth + 1, wrong, empty)})"
    if chosen < 0.57:
        return f"np.dtypes.{rng.choice(DTYPE_CLASSES)}()"
    if chosen < 0.58:
        return rng.choice(["None", repr(type_string(rng).encode())])
    if chosen < 0.68:
        return repr(comma_string(rng, wrong, empty))
    if chosen < 0.78:
        return subarray(rng, depth, wrong, empty)
    if chosen < 0.9:
        return field_list(rng, depth, wrong, empty)
    return field_dict(rng, depth, wrong, empty)


def subarray(rng, depth=0, wrong=0.06, empty=True):
    """A tuple with a dtype and what makes something else of it."""
    chosen = rng.random()
    base = description(rng, depth + 1, wrong, empty)
    if chosen < 0.7:
        shapes = ["2", "1", "(2,)", "(1,)", "(2, 3)", "(3, 1)", "()", "[2, 2]", "np.int8(3)", "np.array(2)"]
        if empty:
            shapes.append("(0,)")
        if rng.random() < wrong:
            shapes = ["-1", "(2, -1)", "2.0", "None", "'a'", "(2**31,)", "(2**16, 2**16)", "2**70", "(1,) * 70"]
        return f"({base}, {rng.choice(shapes)})"
    if chosen < 0.85:
        size = rng.choice(["0", "1", "5", "np.int64(4)", "(3,)"] if rng.random() > wrong else ["-1", "2**31", "2**29", "None", "1.5"])
        return f"({rng.choice(['str', 'bytes', 'np.void', repr('S'), repr('U'), repr('>U'), repr('V')])}, {size})"
    if chosen < 0.95:
        return rng.choice([
            f"(np.record, {field_list(rng, depth + 1, wrong, empty)})",
            f"(np.void, {field_list(rng, depth + 1, wrong, empty)})",
            "('i4', [('low', 'i2'), ('high', 'u2')])",
            "('<f8', {'real': ('f4', 0), 'imag': ('f4', 4, 'title')})",
            "('O', [('a', 'O')])",
            "('i8', 'M8[s]')",
            f"({rng.choice(['str', 'bytes', repr('S4'), repr('>U1')])}, {rng.choice(['[]', field_list(rng, depth + 1, wrong, empty)])})",
            f"({base}, {{'some': 'metadata'}})",
            f"({base}, {description(rng, depth + 1, wrong, empty)})",
        ])
    return f"({base}, {rng.choice(['2, 3', base])}, 1)" if rng.random() < 0.3 else f"({base},)"


NAMES_OF_FIELDS = ["'a'", "'b'", "'c'", "'x'", "'y'", "'f0'", "'f1'", "'é'", "'a b'", "\"it's\"", "''", "'a\\0b'"]
TITLES = ["'t'", "'Title'", "'a'", "None", "1", "('a', 2)", "''", "'b'"]


def field_list(rng, depth=0, wrong=0.06, empty=True):
    """A list of tuples with names, dtypes and maybe shapes and titles."""
    items = []
    for name in rng.sample(NAMES_OF_FIELDS, rng.choice([0, 1, 1, 2, 2, 2, 3, 4])):
        if rng.random() < 0.12:
            name = f"({rng.choice(TITLES)}, {name})"
        if rng.random() < wrong / 2:
            name = rng.choice(["'a'", "1", "None", "b'a'", "('a',)", "('t', 1)", "(1, 2, 3)"])
        item = [name, description(rng, depth + 1, wrong / 2, empty)]
        if rng.random() < 0.2:
            item.append(rng.choice(["2", "(2,)", "(1,)", "(2, 2)", "()", "(0,)" if empty else "3", "1"]))
        if rng.random() < wrong / 3:
            item = rng.choice([item[:1], [*item, "1", "2"]])
        items.append(f"({', '.join(item)},)" if len(item) == 1 else f"({', '.join(item)})")
    return f"[{', '.join(items)}]"


def field_dict(rng, depth=0, wrong=0.06, empty=True):
    """The dictionaries with the names, dtypes, offsets and titles of fields."""
    sizes = {"u1": 1, "i2": 2, ">i4": 4, "f8": 8, "S3": 3, "U2": 8, "O": 8, "V5": 5, "?": 1, "M8[s]": 8, "(2,)i2": 4}
    names = rng.sample(NAMES_OF_FIELDS, rng.choice([0, 1, 2, 2, 3]))
    formats, offsets, end = [], [], 0
    for _ in names:
        if rng.random() < 0.8:
            format, size = rng.choice(list(sizes.items()))
            formats.append(repr(format))
        else:
            size = 8
            formats.append(description(rng, depth + 1, wrong / 2, empty))
        offsets.append(max(0, end + rng.choice([0, 0, 0, 1, 2, 4, 8, -1, -4])))
        end = max(end, offsets[-1] + size)
    if rng.random() < 0.2:
        rng.shuffle(offsets)
    offsets = [str(n) for n in offsets]
    if offsets and rng.random() < wrong:
        offsets[0] = rng.choice(["-1", "2**31", "'0'", "None", "1.0", "np.int16(3)", "True"])
    titles = [rng.choice(["None", *TITLES]) for _ in names]
    if rng.random() < 0.3:
        # The other form, which old versions of Python did not sort.
        fields = [
            f"{name}: ({', '.join([format, offset, *([title] if rng.random() < 0.3 else [])])})"
            for name, format, offset, title in zip(names, formats, offsets, titles)
        ]
        if fields and rng.random() < wrong:
            fields[-1] = rng.choice(["'z': ('i4',)", "'z': 'i4'", "1: ('i4', 0)", "'z': ('i4', 'a')", "'z': ['i4', 0]"])
        return f"{{{', '.join(fields)}}}"
    entries = {"names": f"[{', '.join(names)}]", "formats": f"[{', '.join(formats)}]"}
    if rng.random() < 0.6:
        entries["offsets"] = f"[{', '.join(offsets)}]"
    if rng.random() < 0.2:
        entries["titles"] = f"[{', '.join(titles)}]"
    if rng.random() < 0.3:
        entries["itemsize"] = str(end + rng.choice([0, 1, 3, 8, 16])) if rng.random() > wrong else rng.choice(["1", "-1", "2.5", "None", "2**31"])
    if rng.random() < 0.2:
        entries["aligned"] = rng.choice(["True", "False"] if rng.random() > wrong else ["1", "None"])
    if rng.random() < 0.05:
        entries["metadata"] = "{'some': 'metadata'}"
    if rng.random() < wrong:
        chosen = rng.choice(list(entries))
        entries[chosen] = rng.choice(
            ["[]", "None", "()", "'ab'", "['a']", "['i4', 'i4', 'i4', 'i4']", "{}", "iter([])", "np.dtype('i4')"]
        )
    return "{" + ", ".join(f"{key!r}: {value}" for key, value in entries.items()) + "}"


def shape(rng, ndim=None, largest=4):
    """A tuple. Most dimensions are small, some are 0 or 1, a few are longer than a vector.

    Very few shapes have more than 32 dimensions, which some functions do not accept.
    """
    if ndim is None and rng.random() < 0.005:
        first, last = (shape(rng, rng.randint(0, 2), largest) for _ in range(2))
        return first + (1,) * rng.choice([28, 30, 32, 60]) + last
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
        if rng.random() < 0.05:
            # The sum of the parts is too large, but not the number itself.
            return "complex(3e38, 3e38)" if code == "c8" else "complex(1.5e308, 1.5e308)"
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


def text_of_number(rng):
    """The text of a floating-point or complex number, often with many digits or out of range."""
    digits = lambda *lengths: "".join(rng.choices("0123456789", k=rng.choice(lengths)))
    whole = digits(0, 1, 1, 1, 2, 5, 17, 20, 30, 310)
    fraction = "." + "0" * rng.choice([0, 0, 1, 5, 300]) + digits(1, 3, 16, 25) if rng.random() < 0.5 else ""
    # Next to the limits of half, single and double precision, and to those of the conversion.
    size = abs(rng.choice([0, 0, 5, 38, 45, 308, 323, 340, 400, 512]) + rng.randint(-12, 12))
    exponent = f"{rng.choice('eE')}{rng.choice(['', '+', '-', '-'])}{size}" if rng.random() < 0.7 else ""
    text = f"{rng.choice(['', '', '-', '+'])}{whole or '0'}{fraction}{exponent}"
    chosen = rng.random()
    if chosen < 0.1:
        return f" {text}\t"
    if chosen < 0.15:
        return text.translate({ord("0") + i: 0x660 + i for i in range(10)})
    if chosen < 0.25:
        return rng.choice(["{0}+{1}j", "({0}-{1}j)", "{0}j"]).format(text, digits(1, 3) + exponent)
    return text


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


def whole(rng, dtype, shape, layout=0.6, largest=9, special=()):
    """An array of small whole numbers of any numeric dtype, or of objects.

    Sums of their products are exact. For other numbers the results of BLAS depend on the
    order in which it adds them, which no other library has to have. The `special` ones, like
    ``np.inf``, take the place of a few floating-point numbers.
    """
    kind = dtype.lstrip("<>=|")[0]
    if kind not in "iufcO":
        return array(rng, dtype, shape, layout)
    low = 0 if kind == "u" else -largest
    size = math.prod(shape)
    if size > 40:
        numbers = f"np.arange({size}) * {rng.choice([1, 3, 5, 7])} % {largest - low + 1}"
        text = f"({numbers} - {-low})" if low else f"({numbers})"
        if kind == "c":
            text = f"({text} * {rng.choice(['1j', '(1-1j)', '(1+1j)'])})"
        return laid_out(rng, f"{text}.reshape({shape}).astype({dtype!r})", shape, layout)

    def number():
        real, imag = rng.randint(low, largest), rng.randint(low, largest)
        if special and kind in "fc" and rng.random() < 0.1:
            real = rng.choice(special)
            return f"complex({', '.join(rng.sample([str(real), str(imag)], 2))})" if kind == "c" else real
        return f"{real}{imag:+}j" if kind == "c" else str(real)

    text = f"np.array({nested(rng, shape, number)}, dtype={dtype!r})"
    if size == 0:
        text = f"np.zeros({shape}, dtype={dtype!r})"
    return laid_out(rng, text, shape, layout)


def fractions(rng, dtype, shape, layout=0.6):
    """An array of floating-point numbers between -0.4 and 0.6. All sums and products of them
    are rounded."""
    parts = 2 if dtype in COMPLEX else 1
    factor = rng.choice([0.6180339887, 0.4142135624, 0.7320508076, 0.3819660113])
    numbers = f"np.arange(1, {parts * math.prod(shape) + 1}) * {factor} % 1 - 0.4"
    numbers = f"({numbers}).astype('f{int(dtype[1:]) // parts}').view({dtype!r})"
    return laid_out(rng, f"{numbers}.reshape({shape})", shape, layout)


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


def rationals(rng, shape, layout=0.6, writeable=False):
    """An array of the dtype that NumPy's tests define."""
    numbers = nested(rng, shape, lambda: f"rational({rng.randint(-3, 5)}, {rng.randint(1, 3)})")
    text = f"np.zeros({shape}, dtype=rational)"
    if 0 not in shape:
        text = f"np.array({numbers}, dtype=rational)"
    return laid_out(rng, text, shape, layout, writeable=writeable)


def exponents(rng, shape):
    """An object array of small numbers, whose powers do not fill the memory."""
    return f"np.array({nested(rng, shape, lambda: str(rng.randint(-2, 5)))}, dtype='O').reshape({shape})"


def exact(rng, dtype, shape, layout=0.6):
    """An array of small integers, whose products can be added in any order.

    Only the signs of zeros still depend on it, which ``# ulps: 1`` ignores.
    """
    size, least = math.prod(shape), 0 if dtype[0] == "u" else -5
    text = f"np.array({nested(rng, shape, lambda: str(rng.randint(least, 5)))}).reshape({shape})"
    if size > 12:
        text = f"(np.arange({size}).reshape({shape}) % 11 {'- 5' if least else '// 2'})"
    if dtype[0] == "c" and rng.random() < 0.7:
        text = f"({text} * (1 - 2j))"
    return laid_out(rng, f"{text}.astype({dtype!r})", shape, layout)


def any_array(rng, dtype, shape, layout=0.6, writeable=False):
    """Like `array`, but also for ``T``, a StringDType, and with better objects."""
    if dtype in ["O", "T"]:
        make = objects if dtype == "O" else strings
        return make(rng, shape, layout, writeable)
    return array(rng, swapped(rng, dtype, 0.08), shape, layout, writeable)


def laid_out(rng, text, shape, probability=0.6, bytewise=True, writeable=False, exact=False):
    """An array of the same shape, maybe with another layout in memory.

    Without `bytewise`, the dtype is one that cannot be used with memory from elsewhere. If
    it has to be `exact`, the elements stay the same, too.
    """
    if rng.random() >= probability:
        return text
    ndim = len(shape)
    choices = ["copy", "unaligned"] if bytewise else ["copy"]
    if ndim >= 1:
        choices += ["reversed", "strided"]
    if not writeable:
        choices.append("readonly")
        if ndim >= 1 and not exact:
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
        if exact:
            text = f"np.flip({text}, {axis}).copy()"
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


def overlapping(rng, shape):
    """A writeable array of integers that share memory with each other. There must be an axis."""
    if rng.random() < 0.4:
        # Writing to it gives a warning.
        return f"np.broadcast_arrays(np.arange({shape[-1]}), np.zeros({shape}))[0]"
    steps = [rng.choice([0, 1, 1, 2, 3, -1]) for _ in shape]
    before = sum(-step * n for step, n in zip(steps, shape) if step < 0)
    size = before + 1 + sum(step * n for step, n in zip(steps, shape) if step > 0)
    return f"np.lib.stride_tricks.as_strided(np.arange({size})[{before}:], {shape}, {tuple(8 * step for step in steps)})"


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


def subclass(rng, text, ndim):
    """An array as an instance of a class that is derived from `ndarray`."""
    if ndim == 2 and rng.random() < 0.5:
        return f"np.asmatrix({text})"
    options = rng.choice(["", "", "'__array_priority__': 5.0", "'__array_priority__': -5.0"])
    return f"{text}.view(type('Sub', (np.ndarray,), {{{options}}}))"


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
    "None", "()", "[]", "''", "'abc'", "b'x'", "1.5", "-1", "0", "2**40", "-2**63", "2**63", "10**30",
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


# Changes of code -------------------------------------------------------------


def counting_references(text):
    """Code with two objects in the place of some numbers. Its value tells how many references to
    them there are in the end."""
    body = text.replace("10**30", "one").replace("2.5", "two").replace("\n", "\n    ")
    return (
        f"import sys\none, two = Index(3), Index(1)\ntry:\n    {body}\nexcept Exception:\n    pass\n"
        "sys.getrefcount(one), sys.getrefcount(two)"
    )


def interrupted(rng, line, actions):
    """A line of code with an integer that does something when it is converted, or None if there
    are no integers in it."""
    places = []
    for token in tokenize.generate_tokens(io.StringIO(line).readline):
        if token.type == tokenize.NUMBER and token.string.isdigit():
            start, end = token.start[1], token.end[1]
            places.append((start - (line[start - 1 : start] == "-"), end))
    if not places:
        return None
    start, end = rng.choice(places)
    return f"{line[:start]}Index({line[start:end]}, lambda: {rng.choice(actions)}){line[end:]}"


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


# What functions for sorting and ufuncs take ----------------------------------


def sorting(rng):
    """Arguments of `sort` and `argsort` for arrays without fields. The two ways do not go together."""
    if rng.random() < 0.5:
        kinds = ["'stable'", "'heapsort'", "'quicksort'", "'mergesort'", "None"]
        return keywords(rng, kind=(0.7, mostly(rng, kinds, ["'x'", "1"], 0.03)))
    flags = ["True", "True", "False", "None"]
    return keywords(rng, stable=(0.5, rng.choice(flags)), descending=(0.8, mostly(rng, flags, ["'x'"], 0.02)))


def ufunc_options(rng, shape, dtypes, outputs, out=0.3, signatures=()):
    """The keywords of a ufunc whose result has this shape, and the statement that makes `out` before."""
    options = keywords(
        rng,
        out=(out, "out"),
        dtype=(0.1, rng.choice(dtypes)),
        casting=(0.1, rng.choice(["'no'", "'equiv'", "'safe'", "'same_kind'", "'unsafe'", "'x'"])),
        where=(0.1, array(rng, "?", broadcastable(rng, shape), 0.2)),
        order=(0.05, rng.choice(["'C'", "'F'", "'A'", "'K'"])),
        subok=(0.05, rng.choice(["True", "False"])),
        signature=(0.05 if signatures else 0, rng.choice([*signatures, "'->'"])),
    )
    if "where=" in options and "out=out" not in options:
        # Without it, the result is not initialised.
        options += ", out=out"
    return options, f"out = {rng.choice(outputs)}\n" if "out=out" in options else ""
