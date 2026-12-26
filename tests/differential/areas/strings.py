"""Functions for strings: np.strings, np.char with chararray, and the ufuncs behind them.

The arrays have fixed-width strings (S and U) or variable ones (StringDType, T here).
What else StringDType can do is in stringdtype.py.
"""

import values as v

# Functions of np.strings and np.char, by their arguments: see `arguments`.
UNARY = """
    str_len isalpha isdigit isspace isalnum islower isupper istitle isdecimal isnumeric
    upper lower swapcase capitalize title
""".split()
COMPARISONS = "equal not_equal less less_equal greater greater_equal".split()
SEARCHES = "find rfind index rindex count startswith endswith".split()
STRIPS = "strip lstrip rstrip".split()
PADDING = "center ljust rjust".split()
PARTITIONS = "partition rpartition".split()
# Ufuncs that are not only for strings, so they are in np itself.
GENERAL = [*COMPARISONS, "add", "multiply", "maximum", "minimum"]
FUNCTIONS = [
    *UNARY, *COMPARISONS, *SEARCHES * 3, *STRIPS * 3, *PADDING * 3, *PARTITIONS * 2,
    *["add", "multiply", "zfill", "replace", "expandtabs", "slice"] * 4,
    *["mod", "encode", "decode", "translate"] * 2,
]  # fmt: skip
# Only np.char has these.
CHAR_ONLY = "join split rsplit splitlines".split()
UFUNCS = [*GENERAL, *["add", "multiply"] * 2, *SEARCHES, *UNARY[:10]]

ENCODINGS = """
    utf-8 ascii latin-1 utf-16 utf-16-le utf-32 cp1252 utf-7 punycode idna rot13 hex nonsense
""".split()
ERRORS = "strict ignore replace backslashreplace xmlcharrefreplace surrogateescape nonsense".split()
FORMATS = ["%s", "%d", "%5.2f", "%%", "%r", "%-4s|", "%x", "%(a)s", "%", "%s%s", "a", "%c", "%b"]


# Classes whose objects are text or have one, but not what their methods say.
CLASSES = {
    "Text": """class Text(str):
    __len__ = lambda self: 1
    __str__ = lambda self: Text(self[::-1] + 'text')
""",
    "Data": """class Data(bytes):
    __len__ = lambda self: 2
    __bytes__ = lambda self: b'bytes'
    __str__ = lambda self: 'the data'
""",
    "Str": """class Str:
    def __init__(self, text):
        self.text = text
    __str__ = lambda self: self.text
    __repr__ = lambda self: 'Str'
""",
}


class Words:
    """Strings that belong together, so that functions find parts of one in another."""

    def __init__(self, rng, kind):
        self.rng = rng
        self.bytes = kind == "S"
        make = v.data if self.bytes else v.text
        self.words = [make(rng) for _ in range(rng.randint(1, 4))]

    def word(self):
        return self.rng.choice(self.words)

    def part(self):
        """A piece of a word, often a single character."""
        word = self.word()
        start = self.rng.randint(0, max(len(word) - 1, 0))
        return word[start : start + self.rng.choice([0, 1, 1, 1, 1, 1, 1, 2, 2, 3, 20])]

    def character(self):
        """A single character, or rarely something that is longer or empty."""
        chosen = self.part()[:1]
        if self.rng.random() < 0.4 or not chosen:
            chosen = " " if self.rng.random() < 0.5 else self.rng.choice("xé\0")
            chosen = chosen.encode("latin-1") if self.bytes else chosen
        return chosen if self.rng.random() < 0.95 else self.word()


def dtype(rng, kind):
    """The dtype argument for an array of strings, as source code."""
    if kind == "T":
        return rng.choice(
            ["'T'", "'T'", "np.dtypes.StringDType(na_object=np.nan)", "np.dtypes.StringDType(coerce=False)"]
        )
    size = rng.choice(["", "", "", "1", "2", "5", "20"])
    return repr(rng.choice(["", "", ">"]) + kind + size)


def array(rng, kind, shape, source):
    """An array of strings that a function returns, maybe with an unusual layout."""
    if kind == "O":
        elements = v.nested(rng, shape, lambda: repr(source()) if rng.random() < 0.8 else v.element(rng, "O"))
        return f"np.array({elements}, dtype=object)" if 0 not in shape else f"np.zeros({shape}, object)"
    if 0 in shape:
        text = f"np.zeros({shape}, dtype={dtype(rng, kind)})"
    else:
        text = f"np.array({v.nested(rng, shape, lambda: repr(source()))}, dtype={dtype(rng, kind)})"
    return v.laid_out(rng, text, shape, 0.4, bytewise=kind != "T")


def operand(rng, kind, shape, source):
    """An array, or something that becomes one: a string, a scalar, or lists."""
    chosen = rng.random()
    if chosen < 0.12:
        return repr(source())
    if chosen < 0.17 and kind in "SU":
        return f"np.{'bytes_' if kind == 'S' else 'str_'}({source()!r})"
    if chosen < 0.25 and 0 not in shape:
        return v.nested(rng, shape, lambda: repr(source()))
    if chosen < 0.28:
        return array(rng, "O", shape, source)
    if chosen < 0.30:
        return rng.choice(["None", "1", "2.5", "[1, 2]", "np.array('NaT', 'M8')", "[None]", "[]", "[b'a', 'b']"])
    return array(rng, kind, shape, source)


def other(rng, kind, shape, source):
    """The second operand: of the same kind, or rarely of another one. The source is a method of Words."""
    if rng.random() < 0.1:
        kind = rng.choice([k for k in "SUT" if k != kind])
        if source.__self__.bytes != (kind == "S"):
            source = Words(rng, kind).word
    return operand(rng, kind, v.broadcastable(rng, shape), source)


def integer(rng, shape, low, high):
    """An integer argument: a number, an array, or something that is not allowed."""
    chosen = rng.random()
    if chosen < 0.55:
        return str(rng.randint(low, high))
    if chosen < 0.60:
        return rng.choice(["2**63 - 1", "-2**63", "2**63", "10**20", "-2**31 - 1", "2**62"])
    if chosen < 0.66:
        return rng.choice(["None", "1.0", "'1'", "True", "np.nan", "[]", "np.array(2.5)", "1j", "[1, None]"])
    if chosen < 0.72:
        return f"np.{rng.choice(['int8', 'uint8', 'int64', 'uint64', 'int32'])}({max(low, 0)})"
    code = rng.choice(["i1", "i2", "i4", "i8", "i8", "i8", "u1", "u4", "u8", ">i4", ">i8", "?", "f8", "O"])
    if code in ("u1", "u4", "u8", "?"):
        low = 0
    numbers = v.nested(rng, v.broadcastable(rng, shape), lambda: str(rng.randint(low, high)))
    return f"np.array({numbers}, dtype={code!r})" if rng.random() < 0.7 else numbers


def bounds(rng, shape):
    """The start and end arguments of functions that search."""
    start, end = (integer(rng, shape, -6, 9) for _ in range(2))
    return rng.choice(
        ["", "", f", {start}", f", {start}, {end}", f", start={start}", f", end={end}", f", {start}, None"]
    )


def table(rng, kind, words):
    """The arguments of translate."""
    if kind == "S":
        tables = ["bytes.maketrans(b'ab', b'xy')", "None", "bytes(range(255, -1, -1))", "b'abc'", "'a' * 256"]
        delete = rng.choice(["", "", f", {words.part()!r}", ", None", f", deletechars={words.part()!r}"])
        return f", {rng.choice(tables)}{delete}"
    old, new = words.part(), words.part()
    n = min(len(old), len(new))
    tables = [
        f"str.maketrans({old[:n]!r}, {new[:n]!r})", f"str.maketrans('', '', {old!r})",
        "{97: 'xyz', 98: None, 99: 100}", "{97: 1.5}", "{97: 2**40}", "'bcd' * 50", "None", "{}",
    ]  # fmt: skip
    return f", {rng.choice(tables)}" + rng.choice(["", "", "", ", 'a'", ", deletechars=None"])


def arguments(rng, name, kind, shape, words):
    """What follows the first argument of a function, with a comma in front."""

    def strings(source):
        return other(rng, kind, shape, source)

    if name in UNARY:
        return ""
    if name in COMPARISONS or name in ("add", "maximum", "minimum"):
        return f", {strings(words.word)}"
    if name in SEARCHES:
        return f", {strings(words.part)}{bounds(rng, shape)}"
    if name in STRIPS:
        chars = strings(rng.choice([words.part, words.word]))
        return rng.choice(["", ", None", f", {chars}", f", {chars}", f", chars={chars}"])
    if name in PADDING:
        fill = strings(words.character)
        width = integer(rng, shape, -1, 25)
        return f", {width}" + rng.choice(["", "", f", {fill}", f", {fill}", f", fillchar={fill}"])
    if name in PARTITIONS:
        return f", {strings(words.part)}"
    if name == "multiply":
        return f", {integer(rng, shape, -1, 5)}"
    if name == "zfill":
        return f", {integer(rng, shape, -1, 25)}"
    if name == "replace":
        count = integer(rng, shape, -1, 4)
        new = strings(rng.choice([words.part, words.word]))
        return f", {strings(words.part)}, {new}" + rng.choice(["", "", f", {count}", f", count={count}"])
    if name == "expandtabs":
        size = integer(rng, shape, -1, 9)
        return rng.choice(["", f", {size}", f", {size}", f", tabsize={size}"])
    if name == "slice":
        numbers = [integer(rng, shape, -5, 6) for _ in range(rng.choice([1, 2, 2, 3, 3, 3, 0, 4]))]
        return "".join(f", {n}" for n in numbers)
    if name == "mod":
        values = v.nested(rng, v.broadcastable(rng, shape), lambda: v.element(rng, rng.choice(["i8", "f8", "U", "S", "O"])))
        return ", " + rng.choice([values, values, values, "3", "'a'", "{'a': 1}", "(1, 2)", strings(words.word)])
    if name in ("encode", "decode"):
        encoding, errors = rng.choice(ENCODINGS), rng.choice(ERRORS)
        return rng.choice(
            ["", f", {encoding!r}", f", {encoding!r}, {errors!r}", f", errors={errors!r}", f", None, {errors!r}"]
        )
    if name == "translate":
        return table(rng, kind, words)
    if name == "join":
        lists = v.nested(rng, v.broadcastable(rng, shape), lambda: f"[{words.word()!r}, {words.part()!r}]")
        return ", " + rng.choice([strings(words.word), strings(words.word), lists])
    if name in ("split", "rsplit"):
        limit = integer(rng, shape, -1, 3)
        return rng.choice(["", f", {strings(words.part)}", f", {strings(words.part)}, {limit}", f", maxsplit={limit}", f", None, {limit}"])
    if name == "splitlines":
        return rng.choice(["", ", True", ", False", ", None", f", {integer(rng, shape, 0, 1)}", ", keepends=1"])
    raise ValueError(f"no arguments for {name}")


def kind_and_words(rng, name):
    """The kind of an array that a function is for, and the words in it."""
    kind = rng.choice("SSUUUTTT")
    if name in ("decode", "encode") and rng.random() < 0.85:
        kind = "S" if name == "decode" else "U"
    if name in ("isdecimal", "isnumeric") and kind == "S" and rng.random() < 0.85:
        kind = "U"
    if name in ("maximum", "minimum") and rng.random() < 0.9:
        kind = "T"
    words = Words(rng, kind)
    if name == "mod" and rng.random() < 0.9:
        formats = rng.sample(FORMATS, 2)
        words.words = [f.encode() for f in formats] if kind == "S" else formats
    return kind, words


def function(rng):
    """A call of a function of np.strings or np.char."""
    module = rng.choice(["strings", "char"])
    name = rng.choice(CHAR_ONLY if module == "char" and rng.random() < 0.2 else FUNCTIONS)
    kind, words = kind_and_words(rng, name)
    shape = v.shape(rng, largest=3)
    return f"np.{module}.{name}({operand(rng, kind, shape, words.word)}{arguments(rng, name, kind, shape, words)})"


def ufunc(rng):
    """A ufunc with its own arguments, or one of its methods."""
    name = rng.choice(UFUNCS)
    kind, words = kind_and_words(rng, name)
    shape = v.shape(rng, largest=3)
    module = "np" if name in GENERAL else "np.strings"
    first = operand(rng, kind, shape, words.word)
    second = arguments(rng, name, kind, shape, words)
    if name in SEARCHES:
        # The ufuncs of these names have no defaults.
        module = "np._core.umath"
        second = f", {other(rng, kind, shape, words.part)}, {integer(rng, shape, -3, 4)}, {integer(rng, shape, -3, 9)}"
    if name in GENERAL and name != "multiply" and rng.random() < 0.3:
        return method(rng, f"np.{name}", kind, shape, words)
    options, before = v.ufunc_options(
        rng,
        shape,
        dtypes=[dtype(rng, kind), dtype(rng, "U"), "bool", "object", "int", "'T'"],
        outputs=[array(rng, kind, shape, words.word), f"np.zeros({shape}, {v.dtype(rng, ['?', 'i8', 'i4', 'O', 'f8'])})"],
        out=0.4 if name != "multiply" else 0.8,
        signatures=["'UU->U'", "'TT->?'", "'SS->?'", "'U->?'", "'T->l'", "('T', None, None)", "(None, None, 'O')", "'OO->O'"],
    )
    return f"{before}{module}.{name}({first}{second}{options})"


def method(rng, name, kind, shape, words):
    """reduce, accumulate, reduceat, outer or at."""
    chosen = rng.choice(["reduce", "reduce", "accumulate", "outer", "at", "reduceat"])
    a = array(rng, kind, shape, words.word)
    if chosen == "reduce":
        options = v.keywords(
            rng,
            axis=(0.6, v.axis(rng, len(shape))),
            initial=(0.2, rng.choice([repr(words.word()), "None", "''", "1", "np.nan"])),
            keepdims=(0.2, "True"),
        )
        return f"{name}.reduce({a}{options})"
    if chosen == "accumulate":
        return f"{name}.accumulate({a}, axis={v.axis(rng, len(shape), none=0.05, several=0)})"
    if chosen == "outer":
        return f"{name}.outer({a}, {other(rng, kind, v.shape(rng, 1, 3), words.word)})"
    n = shape[0] if shape else 0
    indices = [rng.randrange(n) for _ in range(rng.randint(0, 4))] if n else []
    if chosen == "at":
        return f"a = {a}\n{name}.at(a, {indices}, {other(rng, kind, (len(indices),), words.word)})"
    return f"{name}.reduceat({a}, np.array({indices}, dtype=int))"


def repeated(rng, array, size):
    """The elements of a small array often and mixed: other algorithms sort long arrays."""
    return f"{array}[np.arange({rng.choice([17, 60, 300])}) * {rng.choice([7, 37, 101])} % 97 % {size}]"


def ordering(rng):
    """Everything that sorts or finds the place of fixed-width strings."""
    kind = rng.choice("SSUUU")
    words = Words(rng, kind)
    shape = v.shape(rng, rng.choice([0, 1, 1, 1, 2]), rng.choice([5, 5, 20]))
    a, b = operand(rng, kind, shape, words.word), other(rng, kind, shape, words.word)
    axis = f", axis={v.axis(rng, len(shape), several=0)}"
    if rng.random() < 0.2:
        a, axis = repeated(rng, array(rng, kind, (5,), words.word), 5), ""
    return rng.choice(
        [
            f"np.{rng.choice(['sort', 'argsort'])}({a}{axis}{v.sorting(rng)})",
            f"a = {array(rng, kind, shape, words.word)}\na.sort({(axis + v.sorting(rng))[2:]})",
            f"np.{rng.choice(['partition', 'argpartition'])}({a}, {rng.choice(['0', '1', '-1', '[0, 1]'])}{axis})",
            f"np.searchsorted(np.sort({a}, axis=None), {b}, side={rng.choice(['left', 'right'])!r})",
            f"a = {a}\nnp.searchsorted(a, {b}, sorter=np.argsort(a))",
            f"np.lexsort(({a}, {a}))",
            f"np.{rng.choice(['argmax', 'argmin', 'max', 'min'])}({a}{axis}{rng.choice(['', ', keepdims=True'])})",
            f"np.unique({a}{rng.choice(['', ', return_index=True, return_inverse=True, return_counts=True', ', sorted=False', ', axis=0'])})",
            f"np.{rng.choice(['union1d', 'intersect1d', 'setdiff1d', 'setxor1d', 'isin'])}({a}, {b})",
            f"np.{rng.choice(['nonzero', 'count_nonzero', 'any', 'all'])}({a})",
        ]
    )


def chararray(rng):
    """The methods and operators of chararray, and the functions that make one."""
    name = rng.choice([*FUNCTIONS, *CHAR_ONLY * 3])
    kind, words = kind_and_words(rng, name)
    if kind == "T" and rng.random() < 0.9:
        kind = "U"
    shape = v.shape(rng, largest=3)
    create = rng.choice(
        [
            f"np.char.array({operand(rng, kind, shape, words.word)}{creation(rng)})",
            f"np.char.asarray({operand(rng, kind, shape, words.word)}{creation(rng)})",
            f"{array(rng, kind, shape, words.word)}.view(np.char.chararray)",
            f"np.char.chararray({shape}, {rng.randint(0, 4)}, {kind == 'U'}, {words.word()!r}{placement(rng, shape)})",
        ]
    )
    chosen = rng.random()
    if chosen < 0.12:
        return create
    if chosen < 0.6 and name not in COMPARISONS + ["add", "multiply", "mod", "slice", "str_len"]:
        return f"{create}.{name}({arguments(rng, name, kind, shape, words)[2:]})"
    if chosen < 0.7:
        index = rng.choice(["0", "-1", "...", "()", "None", "::2", "[0, 0]", "0, 0", "5"])
        if rng.random() < 0.3:
            return f"c = {create}\nc[{index}] = {other(rng, kind, shape, words.word)}"
        return f"c = {create}\nc[{index}]"
    if chosen < 0.75:
        more = v.keywords(rng, axis=(0.3, v.axis(rng, len(shape), several=0)))
        method = rng.choice([f"argsort({(more + v.sorting(rng))[2:]})", f"sort({(more + v.sorting(rng))[2:]})", "tolist()", "T", "copy()", "dumps()[:0]", "tobytes('F')"])
        return f"c = {create}\nc.{method}"
    second = other(rng, kind, shape, words.word)
    if name == "mod" or rng.random() < 0.1:
        return f"{create} % {arguments(rng, 'mod', kind, shape, words)[2:]}"
    expressions = [f"{create} {operator} {second}" for operator in ("==", "!=", "<", "<=", ">", ">=", "+", "+")]
    number = integer(rng, shape, -1, 4)
    expressions += [f"{second} + {create}", f"{create} * {number}", f"{number} * {create}", f"{second} % {create}"]
    expressions += [f"c = {create}\nc {operator}= {value}" for operator, value in [("+", second), ("*", number), ("%", second)]]
    return rng.choice(expressions)


def placement(rng, shape):
    """Where the elements of a chararray are in its buffer."""
    size = rng.choice([1, 2, 4, 8])
    strides = tuple(rng.choice([size, 2 * size, 0, -size]) for _ in shape)
    return v.keywords(rng, offset=(0.1, rng.choice(["1", "4", "0", "-1", "100"])), strides=(0.1, strides), order=(0.1, "'F'"))


def creation(rng):
    """The options of np.char.array."""
    return v.keywords(
        rng,
        copy=(0.1, rng.choice(["True", "False", "None"])),
        itemsize=(0.2, rng.choice(["1", "2", "10", "0", "-1", "None", "2.5", "'a'"])),
        unicode=(0.2, rng.choice(["True", "False", "None", "1"])),
        order=(0.1, rng.choice(["'C'", "'F'", "'A'", "None", "'x'"])),
    )


def internal(rng):
    """Functions that np.strings and np.char are made of."""
    kind, words = kind_and_words(rng, "add")
    shape = v.shape(rng, largest=3)
    compare = rng.random() < 0.5
    if compare and kind == "T" and rng.random() < 0.9:
        kind = "U"
    a = operand(rng, kind, shape, words.word)
    if compare:
        operator = v.mostly(rng, ["'=='", "'!='", "'<'", "'<='", "'>'", "'>='"], ["'=>'", "'x'", "b'=='", "None"])
        rstrip = rng.choice(["True", "False", "True", "1", "None"])
        return f"np.char.compare_chararrays({a}, {other(rng, kind, shape, words.word)}, {operator}, {rstrip})"
    if rng.random() < 0.5:
        # Methods of str and bytes, with any type for the result.
        call = rng.choice(
            ["'upper'", "'zfill', (5,)", "'zfill', ([1, 2, 3],)", "'nonsense'", "'__len__'", "'find', ('a',)",
             "'isalpha'", "'encode', ('utf-8',)", "'__getitem__', (0,)", "'split'", "'zfill', (5, 6)", "1"]
        )  # fmt: skip
        result = rng.choice(["object", "'S'", "'U'", "'S2'", "'U4'", "int", "bool", "float", "'T'"])
        return f"np._core.multiarray._vec_string({a}, {result}, {call})"
    names = ["_center", "_ljust", "_rjust", "_zfill", "_expandtabs", "_replace", "_lstrip_whitespace", "_rstrip_chars",
             "_partition_index", "_rpartition", "_slice", "_expandtabs_length"]  # fmt: skip
    name = rng.choice(names)
    second = {
        "_replace": f", {other(rng, kind, shape, words.part)}, {other(rng, kind, shape, words.part)}, 9",
        "_lstrip_whitespace": "",
        "_rstrip_chars": f", {other(rng, kind, shape, words.part)}",
        "_partition_index": f", {other(rng, kind, shape, words.part)}, {rng.randint(-1, 2)}",
        "_rpartition": f", {other(rng, kind, shape, words.part)}",
        "_slice": f", {rng.randint(-3, 3)}, {rng.randint(-3, 5)}, {rng.choice([1, 1, 2, -1, -2, 0])}",
    }.get(name, f", {v.nested(rng, v.broadcastable(rng, shape), lambda: str(rng.randint(-1, 9)))}")
    if name in ("_center", "_ljust", "_rjust"):
        second += f", {other(rng, kind, shape, words.character)}"
    # These need `out` for S and U, but NumPy writes behind the elements if they are too short.
    out = f", out=np.zeros({shape}, 'T')" if kind == "T" and rng.random() < 0.3 else ""
    return f"np._core.umath.{name}({a}{second}{out})"


def element(rng, words):
    """An object that is stored in an array of strings, as source code."""
    word = words.word()
    text = rng.choice([word, repr(word)]) if isinstance(word, str) else word.decode("latin-1")
    return v.mostly(
        rng,
        [repr(word)] * 6
        + [f"np.str_({text!r})", f"Text({text!r})", f"Str({text!r})", f"np.bytes_({text.encode()!r})", f"Data({text.encode()!r})",
           "5", "-1.5", "None", "True", "2**70", "1e300", "np.float32(0.1)", "np.int8(-3)", "float('nan')", "1j", "np.longdouble(1.5)",
           "np.datetime64('2020-01-02T03')", "np.timedelta64(5, 's')", "decimal.Decimal('1.50')", "datetime.date(2020, 1, 2)",
           f"np.array({word!r})", "np.True_", "np.complex64(1 - 2j)", "np.half(3)"],
        ["b'\\xff'", "'\\ud800'", "'a\\0'", "Str(5)", "Str(Text('xyz'))", "Str(b'a')", "bytearray(b'abc')", "memoryview(b'abcd')",
         "np.void(b'ab')", "np.array([1, 2])", "['a']", "()", "range(2)", "np.array([(1, 2)], 'i4,i4')[0]", "{'a': 1}", "np.array(['ab'])",
         "np.array(None)", "...", "int"],
        0.3,
    )  # fmt: skip


def objects(rng):
    """Arrays of strings made of all kinds of objects, and what else takes such an object for a string."""
    kind = rng.choice("SSUUUT")
    words = Words(rng, kind)
    target = v.mostly(rng, [dtype(rng, kind)], ["None", "'c'", "object", "'V3'", "str", "bytes", "'i4'", "'S0'"], 0.15)
    items = [element(rng, words) for _ in range(rng.choice([1, 1, 2, 3]))]
    item, listed = items[0], f"[{', '.join(items)}]"
    chosen = rng.random()
    if chosen < 0.25:
        function = v.mostly(rng, ["array"], ["asarray", "asanyarray", "char.array", "char.asarray", "char.array"])
        name = "itemsize" if "char" in function else "dtype"
        size = rng.choice(["None", "1", "3"]) if name == "itemsize" else target
        text = f"np.{function}({rng.choice([item, listed, listed, f'[{listed}, {listed}]'])}, {name}={size})"
    elif chosen < 0.35:
        text = rng.choice(
            [f"np.full(2, {item}, {target})", f"np.fromiter({listed}, {target})", f"np.array({listed}, object).astype({target})",
             f"np.array([({item}, {item})], 'S3,U3')", f"np.array([({item}, 1)], [('a', {target}), ('b', 'i1')])",
             f"np.array({item}, object).astype({target})"]
        )  # fmt: skip
    elif chosen < 0.45:
        scalar = rng.choice(["str_", "str_", "bytes_", "bytes_", "void", "dtype('U3').type", "dtype('T').type"])
        more = v.mostly(rng, [""], [", 'utf-8'", ", 'ascii', 'ignore'", ", encoding='latin-1'", ", 3", ", errors='x'", ", dtype='S2'"], 0.3)
        text = f"np.{scalar}({item}{more})"
    elif chosen < 0.5:
        text = f"np.{rng.choice(['min_scalar_type', 'result_type'])}({item})"
    else:
        a = array(rng, kind, (3,), words.word)
        change = [
            f"a[{rng.choice(['0', '...', ':', '1:', '[0, 2]', '[True, False, True]', '()'])}] = {rng.choice([item, item, listed])}",
            f"a.fill({item})", f"a.flat[{rng.choice(['0', ':', '[0]'])}] = {item}", f"np.put(a, 1, {item})", f"np.copyto(a, {item})",
            f"np.place(a, [True, False, True], {listed})", f"a[0:1] += {item}", f"a.setfield({item}, a.dtype)",
        ]  # fmt: skip
        use = [
            f"np.where([True, False, True], a, {item})", f"np.append(a, {item})", f"np.insert(a, 1, {item})", f"np.searchsorted(np.sort(a), {item})",
            f"np.isin(a, {item})", f"{item} in a", f"a == {item}", f"a < {item}", f"a + {item}", f"np.strings.find(a, {item})", f"np.concatenate([a, {listed}])",
            f"np.full_like(a, {item})", f"np.char.join({item}, a)", f"np.strings.replace(a, {item}, {item})", f"np.choose([0, 1, 0], [a, {item}])",
        ]  # fmt: skip
        text = f"a = {a}\n{rng.choice(rng.choice([change, use]))}"
    modules = "".join(f"import {name}\n" for name in ("datetime", "decimal") if f"{name}." in text)
    return modules + "".join(code for name, code in CLASSES.items() if f"{name}(" in text) + text


def long_strings(rng):
    """Searches in long strings, which have algorithms of their own, best tested with repetitions."""

    def repeated(length):
        words = rng.sample(["a", "b", "ab", "aab", "abc", "\xe9a", "a" * rng.randint(3, 60) + "b"], rng.choice([1, 2, 2, 3]))
        return " + ".join(f"{word!r} * {rng.randint(1, max(length // len(word), 1))}" for word in words)

    kind = rng.choice("SUT")
    # NumPy makes mistakes in strings of dtype U that have more than 2500 characters.
    length = rng.choice([100, 800] if kind == "U" else [100, 3000, 3000, 10000, 40000])
    lines = [f"text = {repeated(length)}"]
    if rng.random() < 0.7:
        # A part of the text, or almost one.
        start, size = rng.randint(0, length // 2), rng.choice([1, 5, 6, 60, 100, 101, 300, 1500, length // 2])
        part = f"text[{start}:{start + size}]"
        part = rng.choice([part, part, f"{part} + 'a'", f"{part} + 'c'", f"'b' + {part}", f"{part}[:-1] + 'a' + {part}"])
    else:
        part = repeated(rng.choice([10, 100, 1000]))
    lines.append(f"part = {part}")
    convert = ".encode('latin-1')" if kind == "S" else ""
    a = f"np.array([text{convert}, ('x' + text[::-1]){convert}], {kind!r})"
    b = f"np.array(part{convert}, {kind!r})"
    name = rng.choice([*SEARCHES, "find", "rfind", "count", "replace", *PARTITIONS, "split"])
    more = f", {rng.randint(-length, length)}" if name in SEARCHES and rng.random() < 0.3 else ""
    if name == "replace":
        more = f", {rng.choice(['x', 'xyz', ''])!r}{convert}"
    module = "char" if name == "split" else "strings"
    return "\n".join([*lines, f"np.{module}.{name}({a}, {b}{more})"])


def case(rng):
    make = rng.choices([function, ufunc, ordering, chararray, objects, long_strings, internal], [20, 10, 4, 10, 8, 1, 4])[0]
    return make(rng)
