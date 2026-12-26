"""Random pieces of source code: dtypes, shapes, arrays with all kinds of layouts, scalars.

Every function takes a ``random.Random`` and returns text. The arrays are small, because
differences are at boundaries: of types, of vectors and blocks, and of dimensions.
"""

BOOL = ["?"]
SIGNED = ["i1", "i2", "i4", "i8"]
UNSIGNED = ["u1", "u2", "u4", "u8"]
INTEGERS = SIGNED + UNSIGNED
FLOATS = ["f2", "f4", "f8"]
COMPLEX = ["c8", "c16"]
NUMBERS = BOOL + INTEGERS + FLOATS + COMPLEX
TIMES = ["M8[D]", "M8[s]", "M8[ns]", "M8[M]", "M8[3h]", "m8[D]", "m8[s]", "m8[us]", "m8[Y]", "m8"]
STRINGS = ["S1", "S3", "S7", "U1", "U2", "U5"]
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
    """The value of an element of a dtype (as text like ``i4``), as source code."""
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
    if kind == "U":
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


def array(rng, dtype, shape, layout=0.6):
    """An array with random elements and maybe an unusual layout.

    The dtype is text like ``i4`` without quotation marks, or a list of fields.
    """
    if isinstance(dtype, list) or "," in dtype:
        return laid_out(rng, f"np.zeros({shape}, {dtype!r})", shape, layout)
    size = 1
    for n in shape:
        size *= n
    if size > 40 or (size > 6 and rng.random() < 0.3 and dtype.lstrip("<>=|")[0] in "iufcmM"):
        text = f"np.arange({size}).reshape({shape})"
        if dtype.lstrip("<>")[0] not in "mM":
            text = f"{text}.astype({dtype!r})"
        else:
            text = f"np.arange({size}, dtype={dtype!r}).reshape({shape})" if "[" in dtype else f"{text}.astype('m8')"
    else:
        data = nested(rng, shape, lambda: element(rng, dtype))
        text = f"np.array({data}, dtype={dtype!r})"
        if 0 in shape:
            text = f"np.zeros({shape}, dtype={dtype!r})"
    return laid_out(rng, text, shape, layout)


def laid_out(rng, text, shape, probability=0.6):
    """The same array, maybe with another layout in memory. The shape stays the same."""
    if rng.random() >= probability:
        return text
    ndim = len(shape)
    choices = ["unaligned", "readonly", "copy"]
    if ndim >= 1:
        choices += ["reversed", "strided", "broadcast"]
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
    chosen = [f"{name}={text}" for name, (p, text) in choices.items() if rng.random() < p]
    rng.shuffle(chosen)
    return "".join(f", {argument}" for argument in chosen)
