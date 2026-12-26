"""NumPy's scalars: operators with each other and with Python's numbers, text, methods.

Each of these functions makes code of one sort, which ``fuzz scalars.NAME`` runs alone:

    arithmetic      + - * / // % ** << >> & | ^ divmod @, also in place
    comparison      == != < <= > >=
    conversion      int, float, complex, bool, round, hash, abs, index, math.floor and so on
    creation        np.int8(...) and all other types with values of any kind
    text            str, repr, format with all specs, %, also with other print options
    method          what scalars share with arrays, and what only numbers have
    attribute       real, dtype, T, data, ...
    inherited       all of this for instances of classes that inherit from the types
"""

import values as v
from areas.operators import ARITHMETIC, COMPARISONS, OBJECTS


def operand(rng):
    """What the other side of an operator can be."""
    chosen = rng.random()
    if chosen < 0.45:
        return v.scalar(rng)
    if chosen < 0.55:
        return v.any_scalar(rng)
    if chosen < 0.95:
        return v.number(rng)
    return rng.choice([*OBJECTS, "np.arange(2)", "np.array(3, 'i2')", "np.array([1.5], 'f4')"])


def pair(rng):
    operands = [v.scalar(rng) if rng.random() < 0.85 else v.any_scalar(rng), operand(rng)]
    if rng.random() < 0.25:
        # Two of the same type.
        code = rng.choice(v.NUMBERS)
        operands = [v.scalar(rng, [code]) for _ in range(2)]
    rng.shuffle(operands)
    return operands


def arithmetic(rng):
    a, b = pair(rng)
    operator = rng.choice(ARITHMETIC)
    if operator in ["**", "<<", ">>"] and rng.random() < 0.6:
        b = rng.choice(["0", "1", "2", "3", "-1", "0.5", "7", "8", "63", "64", "np.int8(2)", "np.uint8(9)", "True"])
    chosen = rng.random()
    if chosen < 0.08:
        return f"divmod({a}, {b})"
    if chosen < 0.1:
        return f"pow({a}, {b}, {rng.choice(['None', '3', 'np.int8(5)'])})"
    if chosen < 0.15:
        return f"a = {a}\na {operator}= {b}\na"
    if chosen < 0.18:
        return f"{rng.choice(['-', '+', '~'])}({a})"
    if chosen < 0.25:
        modes = [f"{name}={rng.choice(['raise', 'ignore', 'warn'])!r}" for name in ["divide", "over", "under", "invalid"]]
        return f"with np.errstate({rng.choice(modes)}):\n    x = {a} {operator} {b}"
    return f"{a} {operator} {b}"


def comparison(rng):
    a, b = pair(rng)
    if rng.random() < 0.1:
        dtype = rng.choice([*v.STRINGS, *v.TIMES])
        a, b = (f"np.array({v.element(rng, dtype)}, {dtype!r})[()]" for _ in range(2))
    return f"{a} {rng.choice(COMPARISONS)} {b}"


CONVERSIONS = [
    "bool({})", "int({})", "float({})", "complex({})", "round({})", "round({}, 0)", "round({}, 1)",
    "round({}, -1)", "round({}, 3)", "round({}, None)", "hash({})", "abs({})", "str({})", "repr({})",
    "bytes({})", "len({})", "iter({})", "list({})", "[1, 2, 3][{}:]", "range(5)[{}]", "'ab' * {}",
    "__import__('operator').index({})", "__import__('math').floor({})", "__import__('math').ceil({})",
    "__import__('math').trunc({})", "__import__('math').isnan({})", "hash({0}) == hash({0}.item())",
    "memoryview({})", "isinstance({}, (int, float, complex, str, bytes))", "{}[()]", "{}[...]",
    "{}[None]", "{}[0]", "{}[()].dtype", "sorted([{}, 1])", "{{{}: 1}}", "not {}", "type({}).__mro__",
    "__import__('copy').copy({})", "__import__('copy').deepcopy({})",
    "__import__('pickle').loads(__import__('pickle').dumps({}))", "np.asarray({})", "np.array([{}, {}])",
    "__import__('fractions').Fraction({})", "__import__('decimal').Decimal({})", "int({}) == {}",
    "np.array({}).item()", "__import__('numbers').Number in type({}).__mro__", "bool({} == {})",
]  # fmt: skip


def conversion(rng, x=None):
    x = x or (v.scalar(rng) if rng.random() < 0.8 else v.any_scalar(rng))
    template = rng.choice(CONVERSIONS)
    return template.replace("{0}", "{}").replace("{}", x).replace("{{", "{").replace("}}", "}")


TYPES = """
    bool int8 int16 int32 int64 uint8 uint16 uint32 uint64 float16 float32 float64 complex64
    complex128 str_ bytes_ void datetime64 timedelta64 object_ intp uintp byte ubyte short ushort intc
    uintc long ulong longlong ulonglong half single double csingle cdouble number integer
    signedinteger unsignedinteger inexact floating complexfloating flexible character generic
""".split()
TEXTS = [
    "'12'", "'-3'", "'1.5'", "'nan'", "'-inf'", "'abc'", "'1+2j'", "' 5 '", "'1_000'", "'0x10'", "b'12'",
    "''", "'1e400'", "'300'", "'2000-01-01'", "'NaT'", "'1e-400'", "'infinity'", "'٣'", "'12\\0'", "'True'",
    "b'\\xff'", "'1j'", "'(1+2j)'", "'1e5'", "bytearray(b'12')", "'9' * 20",
]  # fmt: skip


def creation(rng):
    name = rng.choice(TYPES if rng.random() < 0.6 else TYPES[:14])
    chosen = rng.random()
    if chosen < 0.35:
        value = v.number(rng)
    elif chosen < 0.6:
        value = rng.choice(TEXTS)
    elif chosen < 0.75:
        value = v.any_scalar(rng)
    elif chosen < 0.85:
        value = rng.choice([*OBJECTS, "[1, 2]", "[[1.5]]", "[]", "[300]", "['a', 'bc']"])
    elif chosen < 0.97:
        value = v.array(rng, rng.choice([*v.NUMBERS, "S3", "U2", "M8[s]", "m8[D]"]), rng.choice([(), (), (1,), (2,)]))
    else:
        return f"np.{name}()"
    after = ""
    if name in ["datetime64", "timedelta64"] and rng.random() < 0.5:
        after = f", {rng.choice(['D', 's', 'ns', 'Y', '3h', 'generic', 'spam', ('s', 5), None])!r}"
    elif name == "void" and rng.random() < 0.4:
        after = f", {rng.choice(['S3', 'i4', 'i4,f8', [('a', 'u1')], 'V5'])!r}"
    elif name == "str_" and rng.random() < 0.3:
        after = rng.choice([", 'utf-8'", ", 'ascii', 'ignore'", ", 3"])
    elif rng.random() < 0.02:
        after = rng.choice([", 1", ", spam=2", ", dtype='f4'"])
    return f"np.{name}({value}{after})"


def spec(rng):
    """A format specification. Many of the combinations make sense."""
    chosen = rng.random()
    if chosen < 0.05:
        return rng.choice([" ", "spam", "10.", ".f", "0", "%Y", "10s", ">>", "{}"])
    align = rng.choice(["", "", "", "<", ">", "^", "=", "*<", "0>", "x^"])
    sign = rng.choice(["", "", "", "+", "-", " "])
    flags = rng.choice(["", "", "", "z", "#", "0", "#0"])
    width = rng.choice(["", "", "5", "12", "30"])
    grouping = rng.choice(["", "", "", ",", "_"])
    precision = rng.choice(["", "", ".0", ".1", ".3", ".12"])
    kind = rng.choice([*"dfeg", "", *"bcoxXnEFG%s"])
    return align + sign + flags + width + grouping + precision + kind


def text(rng):
    x = v.scalar(rng, v.NUMBERS + v.FLOATS + v.COMPLEX) if rng.random() < 0.85 else v.any_scalar(rng)
    chosen = rng.random()
    if chosen < 0.5:
        return f"format({x}, {spec(rng)!r})"
    if chosen < 0.6:
        return f"{rng.choice(['%d', '%s', '%r', '%5.2f', '%x', '%g', '%e', '%c', '%i', '%o'])!r} % {x}"
    if chosen < 0.9:
        return f"x = {x}\nstr(x), repr(x), f'{{x}}', f'{{x!r}}'"
    named = v.keywords(
        rng,
        precision=(0.5, str(rng.randint(0, 10))),
        legacy=(0.4, rng.choice(["'1.13'", "'1.21'", "'1.25'", "'2.1'", "'2.2'", "False"])),
        floatmode=(0.2, repr(rng.choice(["fixed", "unique", "maxprec", "maxprec_equal"]))),
        suppress=(0.2, "True"),
        sign=(0.2, repr(rng.choice(" +-"))),
        nanstr=(0.1, "'x'"),
    ).removeprefix(", ")
    if rng.random() < 0.3:
        positional = v.keywords(
            rng,
            precision=(0.4, rng.choice(["0", "1", "3", "20", "None"])),
            unique=(0.3, rng.choice(["True", "False"])),
            trim=(0.4, repr(rng.choice("k.0-"))),
            sign=(0.3, "True"),
            pad_left=(0.2, rng.choice(["1", "5"])),
            min_digits=(0.2, "3"),
        )
        return f"np.format_float_{rng.choice(['positional', 'scientific'])}({x}{positional})"
    return f"with np.printoptions({named}):\n    x = str({x}), repr({x}), repr(np.array([{x}]))"


METHODS = [
    "all()", "any()", "argmax()", "argmin()", "argsort()", "astype('f4')", "astype('i1')", "astype(str)",
    "astype('S')", "astype('O')", "astype('m8[s]')", "byteswap()", "choose([1, 2])", "clip(0, 1)",
    "clip(None, 5)", "compress([True])", "conj()", "conjugate()", "copy()", "cumprod()", "cumsum()",
    "diagonal()", "dumps()", "fill(1)", "flatten()", "getfield('i1')", "getfield('u1', 0)", "item()",
    "item(0)", "item(1)", "item(())", "itemset(1)", "max()", "max(axis=0)", "max(initial=3)", "mean()",
    "mean(dtype='f4')", "min()", "newbyteorder()", "nonzero()", "partition(0)", "prod()", "ptp()", "put(0, 1)",
    "ravel()", "repeat(2)", "reshape(1, 1)", "reshape(())", "reshape(2)", "resize((1,))", "round()",
    "round(1)", "round(-1)", "searchsorted(1)", "setfield(1, 'i1')", "setflags(write=False)", "sort()",
    "squeeze()", "std()", "sum()", "sum(axis=0)", "sum(dtype='i8')", "sum(keepdims=True)", "swapaxes(0, 0)",
    "take([0])", "take(0)", "tobytes()", "tofile('/dev/null')", "tolist()", "trace()", "transpose()", "var()",
    "view('i1')", "view()", "view(np.ndarray)", "view('V1')", "to_device('cpu')", "to_device('gpu')",
    "is_integer()", "as_integer_ratio()", "hex()", "bit_count()", "__array__()", "__array__('f4')",
    "__array__(None, copy=False)", "__array_wrap__(np.array(1.5))", "__array_wrap__(np.arange(2), None, True)",
    "__copy__()", "__deepcopy__({})", "__reduce__()", "__getitem__(())", "__round__(2)", "__round__()",
    "__array_namespace__()", "__int__()", "__float__()", "__complex__()", "__index__()", "__bool__()",
    "__format__('')", "__getnewargs__()", "__add__(1)", "__radd__(1)", "__add__(1.5)", "__divmod__(3)",
    "__pow__(2)", "__rpow__(2)", "__eq__(1)", "__lt__('a')", "__hash__()", "__sizeof__()", "__invert__()",
    "__buffer__(0)", "spam()",
]  # fmt: skip
TEXT_METHODS = ["upper()", "decode()", "encode()", "startswith('a')", "split()", "strip()", "join(['1', '2'])"]
STATIC = [
    "np.float64.fromhex({})", "np.float32.fromhex({})", "float.fromhex(np.float64({}).hex())",
    "np.float64.from_number(1)", "np.int64.from_bytes(b'ab')", "np.int8.__class_getitem__(1)", "np.number[int]",
    "np.floating[int, int]", "np.int8.mro()", "np.float64(1.5).hex()", "np.generic.__name__",
    "np.int64(5).to_bytes(3)", "np.dtype({}).type",
]  # fmt: skip


def method(rng, x=None):
    if not x and rng.random() < 0.03:
        text = rng.choice(["'0x1.8p3'", "'1.5'", "'spam'", "'-inf'", "3", "'1'"])
        return rng.choice(STATIC).replace("{}", text)
    x = x or (v.scalar(rng) if rng.random() < 0.7 else v.any_scalar(rng))
    names = METHODS if rng.random() < 0.97 else TEXT_METHODS
    return f"x = {x}\nx.{rng.choice(names)}"


ATTRIBUTES = """
    T base data dtype flags flat imag itemsize nbytes ndim real shape size strides device
    __array_interface__['shape'] __array_interface__['typestr'] __array_struct__.__class__
    __array_priority__ denominator numerator mT __doc__
    __class__ __module__ spam __dict__
""".split()


def attribute(rng, x=None):
    x = x or (v.scalar(rng) if rng.random() < 0.7 else v.any_scalar(rng))
    name = rng.choice(ATTRIBUTES)
    if rng.random() < 0.1 and name.isidentifier():
        return f"x = {x}\nx.{name} = 1\nx"
    if name == "flat":
        return f"list({x}.flat)"
    return f"{x}.{name}"


BASES = {
    "float64": ["1.5", "-2", "'nan'"],
    "float32": ["2.5", "3e10"],
    "float16": ["0.5"],
    "int64": ["7", "-1"],
    "int8": ["100"],
    "uint8": ["200"],
    "longlong": ["3"],
    "complex128": ["1 + 2j", "3"],
    "complex64": ["2 - 1j"],
    "str_": ["'ab'", "'12'", "''"],
    "bytes_": ["b'ab'", "b'7'"],
    "datetime64": ["'2000-01-01'", "'NaT'"],
    "timedelta64": ["5, 's'", "3"],
    "void": ["b'abcd'", "3"],
}
BODIES = [
    "pass",
    "__slots__ = ()",
    "__array_priority__ = 1e9",
    "def __str__(self): return 'S'",
    "def __repr__(self): return 'R'",
    "def __format__(self, spec): return 'F' + spec",
    "def __float__(self): return 10.0\n    def __int__(self): return 11\n    def __index__(self): return 12",
    "def __complex__(self): return 13j\n    def __bool__(self): return False",
    "def __eq__(self, other): return 'eq'\n    def __lt__(self, other): return 'lt'\n    def __hash__(self): return 5",
    "def __eq__(self, other): return NotImplemented",
    "def __add__(self, other): return 'add', type(other)\n    def __radd__(self, other): return 'radd', type(other)",
    "def __add__(self, other): return NotImplemented\n    def __rmul__(self, other): return NotImplemented",
    "def __array__(self, dtype=None, copy=None): return np.array('other')",
    "def __array_wrap__(self, *args): return 'wrapped', args",
    "def item(self, *args): return 'item'\n    shape = 'shape'",
    "def __getitem__(self, index): return 'got' if index == 0 else super().__getitem__(index)",
    "def __new__(cls, *args):\n        self = super().__new__(cls, *args)\n        self.name = args\n        return self",
]


def inherited(rng):
    base = rng.choice(list(BASES))
    before = f"class C(np.{base}):\n    {rng.choice(BODIES)}\n"
    c = f"C({rng.choice(BASES[base])})"
    chosen = rng.random()
    if chosen < 0.65:
        return before + rng.choice([conversion, conversion, method, attribute])(rng, c)
    if chosen < 0.75:
        x = rng.choice(["np.array([c])", "np.array([c], 'U3')", "np.array(c, 'O')", "np.full(2, c)", "np.result_type(c)"])
        return f"{before}c = {c}\n{x}, getattr(c, '__dict__', None)"
    operands = [c, rng.choice([operand(rng), c, "C()"])]
    rng.shuffle(operands)
    return f"{before}{operands[0]} {rng.choice([*ARITHMETIC, *COMPARISONS])} {operands[1]}"


FAMILIES = {
    arithmetic: 35,
    comparison: 10,
    conversion: 12,
    creation: 12,
    text: 12,
    method: 15,
    attribute: 4,
    inherited: 10,
}


def case(rng):
    return rng.choices(list(FAMILIES), list(FAMILIES.values()))[0](rng)
