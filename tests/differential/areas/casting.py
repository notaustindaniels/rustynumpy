"""Dtypes, casts, and the functions that make arrays from something else.

Each section below makes code about one subject:

* ``dtypes``: `np.dtype` with everything it accepts, and all that a dtype can do;
* ``relations``: questions about types, such as `np.can_cast` and `np.result_type`;
* ``casts``: `astype` between all pairs of dtypes, `np.copyto`, and casts within shared memory;
* ``conversions``: `np.array` and its variants with nested sequences, scalars and objects that
  support one of the protocols;
* ``creations``: `np.full`, `np.arange`, `np.linspace`, `np.fromiter` and so on;
* ``buffers``: the memory of arrays in `memoryview`, `bytes`, `array.array` and `ctypes`.
"""

import math

import values as v

BOOLS = ["True", "False"]
CASTING = ["'no'", "'equiv'", "'safe'", "'same_kind'", "'unsafe'", "'same_value'"]


def case(rng):
    sections = {dtypes: 20, relations: 12, casts: 25, conversions: 22, creations: 13, buffers: 8}
    [section] = rng.choices(list(sections), sections.values())
    return section(rng)


# Dtypes with something that others of the same kind do not have.
SPECIAL_DTYPES = [
    *(f"np.dtypes.StringDType({arguments})" for arguments in v.STRING_DTYPES),
    "np.dtype('i4', metadata={'a': 1})",
    "np.dtype('>f8', metadata={'b': 2})",
    "np.dtype('S3', metadata={'a': 1})",
    "np.dtype('M8[s]', metadata={'a': 1})",
    "np.dtype([('a', 'i4')], metadata={'a': 1})",
    "np.dtype([('a', 'u1'), ('b', '<f8')], align=True)",
    "np.dtype([('a', 'u1'), ('b', [('c', 'i2'), ('d', 'f4')])], align=True)",
    "np.dtype([(('title', 'a'), 'u1'), ('b', '<f8')])",
    "np.dtype({'names': ['b', 'a'], 'formats': ['u1', 'f4'], 'offsets': [8, 0], 'itemsize': 12})",
    "np.dtype(('i4', [('low', 'i2'), ('high', 'i2')]))",
    "np.dtype((np.record, [('a', 'i4'), ('b', 'f8')]))",
    "np.dtype(rational)",
]
# Subclasses of arrays. The second one shows which arrays are made on the way to a result.
SUBCLASSES = [
    "class A(np.ndarray):\n    pass\n",
    "class A(np.ndarray):\n    def __array_finalize__(self, obj):\n"
    "        print(type(obj).__name__, self.shape, self.strides, self.dtype, self.flags.num)\n",
    "class A(np.ndarray):\n    def __array_finalize__(self, obj):\n"
    "        if isinstance(obj, A):\n            raise RuntimeError('no copy')\n",
    "class A(np.ndarray):\n    __array_finalize__ = None\n",
]


def usually(rng, usual, unusual, rate=0.03):
    """One of the usual texts, or seldom an unusual one. With several arguments, few calls fail."""
    return v.mostly(rng, usual, unusual, rate)


def casting(rng):
    return usually(rng, CASTING, ["'safest'", "0", "None", "'unsafe '", "b'safe'"])


def order(rng):
    return usually(rng, ["'C'", "'F'", "'A'", "'K'", "None", "'c'"], ["'X'", "'CF'", "1", "b'C'", "''"])


def device(rng):
    return rng.choice(["'cpu'", "None", "'gpu'", "'\\ud800'"])


# Dtypes ----------------------------------------------------------------------

ATTRIBUTES = """
    type kind char num str name byteorder itemsize alignment flags hasobject isnative isbuiltin
    isalignedstruct names fields subdtype shape ndim base descr metadata
""".split()
BYTE_ORDERS = "S < > = | big little native N I swap L".split()


def dtypes(rng):
    kinds = {
        made: 25, attributes: 20, reordered: 10, used: 15, compared: 22, unpickled: 3, other_dtypes: 5, with_mixin: 3,
    }  # fmt: skip
    [make] = rng.choices(list(kinds), kinds.values())
    return make(rng)


def made(rng):
    options = v.keywords(
        rng,
        align=(0.2, usually(rng, [*BOOLS, "np.True_"], ["1", "0", "'a'", "None", "[]"])),
        copy=(0.05, usually(rng, [*BOOLS, "1"], ["'a'", "None", "[]", "np.zeros(2)"])),
        metadata=(0.06, usually(rng, ["{'a': 1}", "{}", "{1: 'b', 'a': 2}"], ["None", "[]", "1"])),
    )
    return f"np.dtype({v.description(rng)}{options})"


def attributes(rng):
    chosen = ", ".join(f"d.{name}" for name in rng.sample(ATTRIBUTES, 3))
    return f"d = {made(rng)}\n({chosen}, str(d), repr(d))"


def reordered(rng):
    order = usually(rng, ["", *map(repr, BYTE_ORDERS)], ["'x'", "1", "None", "''", "'<>'"])
    return f"{made(rng)}.newbyteorder({order})"


def used(rng):
    """What one can do with a dtype `d`."""
    index = rng.choice(["0", "-1", "1", "5", "'a'", "'f0'", "'t'", "None", "1.5", "np.int8(0)"])
    several = rng.sample(["a", "b", "c", "f0", "t"], rng.randint(0, 3))
    names = usually(
        rng,
        [repr(rng.sample("abcdxyz", n)) for n in (0, 1, 2, 2, 3)],
        ["None", "'ab'", "[1, 2]", "(1,)", "['a', 'a']"],
        0.2,
    )
    use = rng.choice([
        "len(d), bool(d), hash(d) == hash(np.dtype(d.str))",
        f"d[{index}]",
        f"d[{several}]",
        f"d[[np.str_({rng.choice(['a', 'f0', 'x'])!r}), {rng.choice(['a', 'f0', 'b'])!r}]]",
        f"d * {rng.choice(['0', '1', '2', '-1', '1.5', 'np.int8(2)', '2**40'])}",
        "2 * d",
        "import pickle\n[pickle.loads(pickle.dumps(d, protocol)) for protocol in range(6)]",
        "d.__reduce__()[1:]",
        "import copy\n(copy.copy(d), copy.deepcopy(d), copy.copy(d) is d)",
        f"d.names = {names}\n(d, d.fields, hash(d) == hash(np.dtype(d.descr)))",
        "np.dtype(d) is d, np.dtype(d.descr), np.dtype(d.str)",
        "np.zeros(2, d)",
        "[name for name in dir(d) if not name.startswith('__')]",
        f"d.newbyteorder(new_order={rng.choice(BYTE_ORDERS)!r})",
        "e = np.dtype(*d.__reduce__()[1])\ne.__setstate__(d.__reduce__()[2])\ne",
        "del d.names\nd",
        f"d.{rng.choice(ATTRIBUTES)} = 1",
    ])
    return f"d = {made(rng)}\n{use}"


def compared(rng):
    if rng.random() < 0.05:
        return f"d = {made(rng)}\ne = {made(rng)}\nd != e or hash(d) == hash(e)"
    other = rng.choice([v.description(rng), "d", "d.newbyteorder()", "d.descr", "None", "1", "'nothing'"])
    return f"d = {made(rng)}\ne = {other}\nd {rng.choice(['==', '==', '!=', '<', '<=', '>', '>='])} e"


def other_dtypes(rng):
    """Dtypes from other objects, and calls of the classes of dtypes."""
    size = rng.choice(["", "", "3", "-1", "2**31", "None", "'a'", "1, 2", "size=3"])
    missing = rng.choice(["None", "np.nan", "'na'", "float('inf')", "1", "np._NoValue"])
    settings = v.keywords(rng, coerce=(0.5, rng.choice([*BOOLS, "1", "None"])), na_object=(0.6, missing))[2:]
    described = v.description(rng)
    arguments = rng.choice([
        "", "align=True", f"dtype={described}", f"{described}, True", f"{described}, False, True",
        "'i4', x=1", "'i4', 0, 0, {}, 1",
    ])
    return rng.choice([
        f"import types\nnp.dtype(types.SimpleNamespace(dtype={described}))",
        f"import types\nnp.dtype(types.SimpleNamespace(dtype={made(rng)}))",
        f"import types\nnp.dtype(types.SimpleNamespace(__numpy_dtype__={made(rng)}, dtype=1))",
        f"class A:\n    dtype = {made(rng)}\nnp.dtype(A), np.dtype(A())",
        f"class A(np.void):\n    dtype = {made(rng)}\nnp.dtype(A)",
        f"class A(np.{rng.choice(v.NUMPY_TYPES[:-1])}):\n    pass\nnp.dtype(A)",
        f"np.dtype({v.array(rng, rng.choice(v.NUMBERS), v.shape(rng))})",
        f"np.dtype({v.scalar(rng)})",
        f"np.dtypes.{rng.choice(v.DTYPE_CLASSES)}({size})",
        f"np.dtypes.StringDType({settings})",
        f"np.dtype[{rng.choice(['np.float64', 'int, float', '()', '(int,)'])}]",
        f"np.dtype({arguments})",
    ])


# Classes that extend the type of a scalar and have another base before or after it. If it is
# before, the scalars count as objects. Without integers and bytes, for which NumPy crashes.
WITH_MIXIN = [
    f"class M:\n    pass\nclass A({bases}):\n    pass\n"
    for name in ("float64", "float32", "complex128", "str_", "datetime64", "void")
    for bases in (f"M, np.{name}", f"np.{name}, M")
] + [
    f"class M({base}):\n    pass\nclass A(M, np.{name}):\n    pass\n"
    for base, name in [("float", "float64"), ("complex", "complex128"), ("str", "str_"), ("bytes", "bytes_")]
]


def with_mixin(rng):
    """Questions about a class that extends the type of a scalar, and about its instances."""
    definition = rng.choice(WITH_MIXIN)
    if "bytes_" in definition or "void" in definition:
        value = "b'12'"
    else:
        value = "'2000'" if "datetime64" in definition else "2"
    use = rng.choice([
        "np.dtype(A)",
        "np.zeros(2, A)",
        "np.arange(3).astype(A)",
        "np.can_cast(A, 'f8'), np.can_cast('S2', A)",
        "np.result_type(A, 'f4')",
        "np.issubdtype(A, np.inexact)",
        "np.dtype([('a', A), ('b', 'i4')])",
        "np.dtype((A, 2))",
        "a.dtype, a.itemsize, a.nbytes",
        "np.array(a)",
        "np.array([a, a])",
        "np.array([[a], [1]])",
        "np.array([a], 'f8')",
        "np.array([a, 'b'], 'S')",
        "np.result_type(a, 'f4')",
        "np.min_scalar_type(a)",
        "np.full(2, a)",
        "np.isscalar(a)",
        "np.zeros(1, 'f4') + a",
        "np.float32(1) + a, a + np.float32(1)",
        "np.array([a]) == a",
    ])
    return f"{definition}a = A({value})\n{use}"


# What `__setstate__` does not expect, for all parts of a state.
WRONG_STATE = [
    ["5", "-1", "'a'", "2.0", "None", "2**31"],  # version
    ["'é'", "''", "'<>'", "1", "None", "b''"],  # byte order
    ["1", "(1, 2)", "('i4', 2)", "(np.dtype('i4'), 'a')", "(np.dtype('i4'), (2.5,))"],  # subarray
    ["['a', 'b']", "None", "'ab'"],  # names
    ["None", "[]", "5"],  # fields
    ["'a'", "None", "2.0", "2**70"],  # size
    ["'a'", "None", "1.5"],  # alignment
    ["'a'", "2.5", "None"],  # flags
]


def unpickled(rng):
    """Calls `__setstate__` with what pickles of all versions have in them, or with a mistake.

    The parts must belong together, or NumPy crashes later. Therefore nothing remains of a
    dtype whose state has a mistake.
    """
    order, none = rng.choice(["'<'", "'>'", "'='", "b'>'"]), rng.choice(["'|'", "'='", "'<'"])
    names, fields = rng.choice([
        ("('a', 'b')", "'a': (np.dtype('>i4'), 0), 'b': (np.dtype('f4'), 4)"),
        ("('b',)", "'b': (np.dtype(('i2', 3)), 0, 't'), 't': (np.dtype(('i2', 3)), 0, 't')"),
        # as they come from Python 2
        ("(b'a', b'b')", "b'b': (np.dtype('S3'), 5), b'a': (np.dtype('f4'), 0)"),
    ])
    metadata = rng.choice(["None", "{}", "{'a': 1}"])
    dtype, parts = rng.choice([
        ("V8", ["3", none, "None", names, f"{{{fields}}}", "8", "1", "0"]),
        ("V8", ["4", none, "None", names, f"{{{fields}}}", "16", "4", "0", metadata]),
        ("i4,i4", ["2", none, "None", names, f"{{{fields}}}", "8", "1"]),
        ("V8", ["1", none, "None", f"{{-1: {names}, {fields}}}", "8", "1"]),
        ("V8", [none, "None", f"{{-1: {names}, {fields}}}", "8", "1"]),
        ("V8", ["3", none, "None", "('a',)", "{'a': (np.dtype('O'), 0)}", "8", "8", "27"]),
        ("V8", ["3", none, "(np.dtype('i4'), (2,))", "None", "None", "8", "4", "0"]),
        ("V8", ["3", none, "(np.dtype('>i2'), 2.5)", "None", "None", "4", "2", "0"]),
        ("V8", ["3", none, "None", "None", "None", "5", "1", "0"]),
        ("S3", ["3", none, "None", "None", "None", "5", "1", "0"]),
        ("U3", ["3", order, "None", "None", "None", "20", "4", "8"]),
        ("i4", ["3", order, "None", "None", "None", "-1", "-1", "0"]),
        ("f8", ["4", order, "None", "None", "None", "-1", "-1", "0", metadata]),
        ("O", ["3", "'|'", "None", "None", "None", "-1", "-1", "63"]),
        ("M8[s]", ["4", order, "None", "None", "None", "-1", "-1", "0", f"({metadata}, (b'D', 25, 1, 1))"]),
        ("m8", ["4", order, "None", "None", "None", "-1", "-1", "0", f"({metadata}, ('ms', 10))"]),
    ])
    if rng.random() < 0.75:
        return f"d = np.dtype({dtype!r}, copy=True)\nd.__setstate__(({', '.join(parts)}))\nd"
    if len(parts) >= 7:
        place = rng.randrange(min(len(parts), 8))
        parts[place] = rng.choice(WRONG_STATE[place])
    if rng.random() < 0.2:
        parts = parts[: rng.randint(0, 4)]
    state = f"({', '.join(parts)},)" if parts else "()"
    return f"np.dtype({dtype!r}, copy=True).__setstate__({usually(rng, [state], ['None', '', '1, 2', 'state=()'])})"


# Relations of types ----------------------------------------------------------

RELATIONS = """
    can_cast can_cast promote_types promote_types result_type result_type min_scalar_type
    common_type mintypecode issubdtype isdtype isscalar iscomplexobj isrealobj iscomplex isreal
    real_if_close nan_to_num finfo iinfo typename sctypeDict tables
""".split()
KINDS = [
    "bool", "signed integer", "unsigned integer", "integral", "real floating", "complex floating", "numeric",
]  # fmt: skip
LIMITS = {
    "finfo": """
        bits dtype eps epsneg iexp machep max maxexp min minexp negep nexp nmant precision
        resolution smallest_normal smallest_subnormal tiny
    """,
    "iinfo": "bits kind min max dtype key",
}
# Without the names of long doubles, which are others.
TABLES = ["np.typecodes", "np.ScalarType", "[k for k in np.sctypeDict if str(k)[-3:] not in ('128', '256')]"]


def operand(rng):
    """An argument of `np.result_type`: a dtype, an array, a scalar or a Python number."""
    simple = [*v.NUMBERS, *v.OTHERS]
    return rng.choice([
        lambda: v.dtype(rng, simple),
        lambda: v.dtype(rng, simple),
        lambda: rng.choice([v.description(rng, 1), v.description(rng, 1), rng.choice(SPECIAL_DTYPES)]),
        lambda: v.number(rng),
        lambda: rng.choice(["1", "2.5", "1j", "True", "300", "2**63", "2**70"]),
        lambda: v.array(rng, rng.choice([*v.NUMBERS, *v.TIMES, *v.STRINGS]), v.shape(rng, rng.randint(0, 2))),
    ])()


def relations(rng):
    name = rng.choice(RELATIONS)

    def dtype():
        chosen = rng.random()
        if chosen < 0.55:
            return v.dtype(rng, [*v.NUMBERS, *v.OTHERS])
        return rng.choice(SPECIAL_DTYPES) if chosen < 0.65 else v.description(rng)

    kind = lambda: "np." + rng.choice(v.ABSTRACT_TYPES)
    if name == "can_cast":
        first = dtype() if rng.random() < 0.8 else operand(rng)
        return f"np.can_cast({first}, {dtype()}{v.keywords(rng, casting=(0.6, casting(rng)))})"
    if name == "promote_types":
        return f"np.promote_types({dtype()}, {dtype()})"
    if name == "result_type":
        return f"np.result_type({', '.join(operand(rng) for _ in range(rng.choice([0, 1, 2, 2, 2, 3, 4])))})"
    if name == "min_scalar_type":
        return f"np.min_scalar_type({rng.choice([operand(rng), v.number(rng), v.number(rng), nested(rng)])})"
    if name == "common_type":
        arrays = [v.array(rng, rng.choice([*v.NUMBERS, "O"]), v.shape(rng, 1), 0) for _ in range(rng.randint(0, 3))]
        return f"np.common_type({', '.join(arrays)})"
    if name == "mintypecode":
        codes = rng.choice(["".join(rng.sample(v.TYPE_CODES, 3)), rng.sample(v.TYPE_CODES, 2)])
        typeset, default = rng.choice(["GDFgdf", "fd", "Dd", ""]), rng.choice("dfD")
        options = v.keywords(rng, typeset=(0.3, repr(typeset)), default=(0.3, repr(default)))
        return f"np.mintypecode({codes!r}{options})"
    if name == "issubdtype":
        first = rng.choice([dtype(), kind()])
        return f"np.issubdtype({first}, {rng.choice([dtype(), kind(), 'np.' + rng.choice(v.NUMPY_TYPES)])})"
    if name == "isdtype":
        wanted = usually(
            rng,
            [repr(rng.choice(KINDS)), repr(tuple(rng.sample(KINDS, 2))), "np.float64", "(np.int8, 'bool')"],
            ["'float'", "1", "np.dtype('i4')"],
            0.3,
        )
        return f"np.isdtype({rng.choice([dtype(), f'np.dtype({dtype()})', 'np.int8'])}, {wanted})"
    if name == "nan_to_num":
        number = lambda: rng.choice([v.number(rng), "None", "[1.5]", "np.nan"])
        numbers = {name: (0.3, number()) for name in ("nan", "posinf", "neginf")}
        options = v.keywords(rng, copy=(0.3, rng.choice(BOOLS)), **numbers)
        return f"a = {inexact(rng)}\nb = np.nan_to_num(a{options})\n(a, b)"
    if name == "real_if_close":
        return f"np.real_if_close({inexact(rng)}{v.keywords(rng, tol=(0.4, rng.choice(['1', '1000', '0.1', 'None'])))})"
    if name.startswith("is"):
        array = v.array(rng, rng.choice([*v.NUMBERS, "O", "S3"]), v.shape(rng))
        return f"np.{name}({rng.choice([v.number(rng), nested(rng), array])})"
    if name in LIMITS:
        wanted = v.FLOATS + v.COMPLEX if name == "finfo" else v.INTEGERS
        other = rng.choice([v.scalar(rng), dtype(), "int", "float", "1.5"])
        type_or_number = rng.choice([v.dtype(rng, wanted), v.scalar(rng, wanted), other])
        chosen = ", ".join(f"i.{a}" for a in rng.sample(LIMITS[name].split(), 4))
        return f"i = np.{name}({type_or_number})\n(repr(i), str(i), {chosen})"
    if name == "typename":
        return f"np.typename({usually(rng, list(map(repr, v.TYPE_CODES)), ['x', '1', repr('S1')])})"
    if name == "sctypeDict":
        return f"np.sctypeDict[{rng.choice([*v.TYPE_NAMES, *v.WRONG_NAMES])!r}]"
    return rng.choice(TABLES)


def inexact(rng):
    """An argument of functions for floating-point numbers."""
    array = v.array(rng, rng.choice([*v.FLOATS, *v.COMPLEX, "i4", "O"]), v.shape(rng))
    return rng.choice([array, array, v.number(rng), nested(rng)])


# Casts -----------------------------------------------------------------------

EVERYTHING = [*v.NUMBERS, *v.OTHERS, "T"]
STRUCTS = [
    *v.STRUCTS,
    # Those with one field can be cast to simple types and back.
    [("a", "f4")],
    [("a", ">i2", (2,))],
    [("a", "O")],
    [("", "S3")],
    # Two that differ in the order and the names of the fields, for casts to one another.
    [("a", "f8"), ("b", "i2")],
    [("b", "U2"), ("a", "u1")],
    [("a", "M8[s]"), ("b", "O")],
]
NUMBERS_AS_TEXT = [
    "0", "1", "-3", " 12 ", "+5", "300", "70000", "-129", "1.5", ".5", "5.", "1e5", "1e400", "-1e-400",
    "0.1", "nan", "-nan", "NaN", "inf", "-Infinity", "1j", "(1+2j)", "1+2j", "1-1e400j", "True", "False",
    "0x10", "1_000", "1__0", "", " ", "abc", "1 2", "12abc", "99999999999999999999", "-9223372036854775808",
    "18446744073709551615", "1970-01-01", "NaT", "2000-02-30", "12", "7", "\u0661", "1\t", "e5", "None",
]  # fmt: skip
INTEGERS_AS_TEXT = ["0", "1", "-3", " 12 ", "+5", "7", "12", "100"]
DATE, DATETIME, TIMEDELTA = (f"__import__('datetime').{name}" for name in ("date", "datetime", "timedelta"))
ANYTHING = [
    "None", "'a'", "[1]", "(1, 2)", "[]", "{}", "10**30", "True", "np.nan", "1+2j", "-0.0", "10**400",
    "np.datetime64('2000-01-01')", "np.timedelta64(3, 'h')", "np.str_('5')", "np.bytes_(b'5')", "np.array(3)",
    "np.array([1, 2])", "np.zeros(1, 'i4,f8')[0]", "object", "Ellipsis", "range(2)", "b'\\xff'", "'\\udc80'",
    "rational(1, 2)", "rational(4)",
    f"{DATE}(2000, 1, 2)", f"{TIMEDELTA}(1, 2, 3)", "__import__('fractions').Fraction(1, 3)",
    "__import__('decimal').Decimal('1.5')",
]  # fmt: skip


def anything(rng):
    """An object that could be converted to a number or a date, as source code."""
    chosen = rng.random()
    if chosen < 0.35:
        return v.number(rng)
    if chosen < 0.55:
        text = v.text_of_number(rng) if rng.random() < 0.2 else rng.choice(NUMBERS_AS_TEXT)
        return repr(text if chosen < 0.5 else text.encode())
    return rng.choice(ANYTHING)


def source(rng, shape):
    """An array to cast."""
    chosen = rng.random()
    if chosen < 0.12:
        return filled_struct(rng, rng.choice(STRUCTS), shape)
    if chosen < 0.15:
        return v.strings(rng, shape)
    if chosen < 0.18:
        return v.laid_out(rng, f"np.ones({shape}, {rng.choice(SPECIAL_DTYPES)})", shape, bytewise=False)
    dtype = rng.choice(EVERYTHING)
    if "," in dtype:
        return filled_struct(rng, dtype, shape)
    if dtype[0] not in "SUTO":
        return v.array(rng, v.swapped(rng, dtype), shape)
    if 0 in shape:
        return v.laid_out(rng, f"np.zeros({shape}, {dtype!r})", shape, bytewise=dtype != "T")
    if dtype == "O":
        elements = lambda: rng.choice([anything(rng), v.number(rng)])
        # Other functions would take sequences for more dimensions.
        items = ", ".join(elements() for _ in range(math.prod(shape)))
        return v.laid_out(rng, f"np.fromiter([{items}], 'O').reshape({shape})", shape)
    # More often than not all of them can become numbers.
    limits = [v.text_of_number(rng) for _ in range(4)]
    texts = rng.choice([v.WORDS, NUMBERS_AS_TEXT, INTEGERS_AS_TEXT, INTEGERS_AS_TEXT, limits])
    convert = str.encode if dtype[0] == "S" else str
    if dtype[0] in "SU":
        dtype = dtype[0] if texts is limits else rng.choice([v.swapped(rng, dtype), dtype[0] + "20", dtype[0]])
    items = v.nested(rng, shape, lambda: repr(convert(rng.choice(texts))))
    return v.laid_out(rng, f"np.array({items}, {dtype!r})", shape, bytewise=dtype != "T")


def filled_struct(rng, dtype, shape):
    """A structured array. Its bytes count from 0 upwards, unless they would be no valid elements."""
    text = f"np.zeros({shape}, {dtype!r})"
    if not {"O", "U"} & set(str(dtype)) and rng.random() < 0.7:
        size = f"{math.prod(shape)} * np.dtype({dtype!r}).itemsize"
        text = f"np.arange({size}).astype('u1').view({dtype!r}).reshape({shape})"
    return v.laid_out(rng, text, shape)


def target_dtype(rng):
    """The dtype argument of a cast."""
    chosen = rng.random()
    if chosen < 0.7:
        return v.dtype(rng, [*EVERYTHING, "S", "U", "V", "S20", "U20"])
    if chosen < 0.78:
        return repr(rng.choice(STRUCTS))
    if chosen < 0.83:
        return rng.choice(SPECIAL_DTYPES)
    if chosen < 0.88:
        return f"np.dtypes.{rng.choice(v.DTYPE_CLASSES)}"
    # NumPy writes outside of its memory if the source is a subarray and the target an empty one.
    return v.description(rng, 1, empty=False)


def casts(rng):
    kinds = {
        astype: 70, copyto: 20, other_casts: 6, long_casts: 2, overlapping: 2, windows: 2, long_doubles: 3,
    }  # fmt: skip
    [make] = rng.choices(list(kinds), kinds.values())
    return make(rng)


def cast_shape(rng):
    return v.shape(rng, rng.choice([0, 1, 1, 1, 2, 2, 3]), 3)


def astype(rng):
    shape = cast_shape(rng)
    a = source(rng, shape)
    if rng.random() < 0.05:
        options = v.keywords(rng, copy=(0.5, rng.choice(BOOLS)), device=(0.2, device(rng)))
        return f"np.astype({a}, {target_dtype(rng)}{options})"
    options = v.keywords(
        rng,
        casting=(0.2, casting(rng)),
        order=(0.15, order(rng)),
        copy=(0.15, usually(rng, [*BOOLS, "None"], ["np._CopyMode.IF_NEEDED", "2", "'a'"], 0.1)),
        subok=(0.1, usually(rng, BOOLS, ["None", "2", "'a'"])),
    )
    call = f"a.astype({target_dtype(rng)}{options})"
    prefix = ""
    if rng.random() < 0.08:
        prefix, a = rng.choice(SUBCLASSES), f"np.asarray({a}).view(A)"
    if rng.random() < 0.3:
        return f"{prefix}a = {a}\nb = {call}\n(b is a, np.shares_memory(a, b))"
    if rng.random() < 0.05:
        how = rng.choice(["over='raise'", "invalid='raise'", "all='ignore'", "all='raise'"])
        return f"a = {a}\nwith np.errstate({how}):\n    b = {call}\nb"
    return f"{prefix}a = {a}\n{call}"


def destination(rng, shape):
    """An array to write to, which is seldom read-only."""
    text = source(rng, shape)
    while text.startswith(("readonly(", "np.broadcast_to(")) and rng.random() < 0.9:
        text = source(rng, shape)
    return text


def copyto(rng):
    shape = cast_shape(rng)
    b = source(rng, v.broadcastable(rng, shape)) if rng.random() < 0.75 else anything(rng)
    mask = v.array(rng, rng.choice(["?", "?", "?", "i1"]), v.broadcastable(rng, shape), 0.3)
    where = rng.choice([mask, mask, *BOOLS, "[True]", "None"])
    options = v.keywords(rng, casting=(0.5, rng.choice(["'unsafe'", casting(rng)])), where=(0.25, where))
    return f"a = {destination(rng, shape)}\nnp.copyto(a, {b}{options})\na"


def other_casts(rng):
    use = rng.choice([
        f"a[...] = {anything(rng)}\na",
        f"a.fill({anything(rng)})\na",
        f"a.byteswap({rng.choice(['', 'True', 'inplace=False'])})",
        f"np.copy(a{v.keywords(rng, order=(0.5, order(rng)), subok=(0.3, 'True'))})",
        f"a.copy({rng.choice(['', order(rng)])})",
        "a.tolist()",
        f"a.view({target_dtype(rng)})",
        f"import pickle\npickle.loads(pickle.dumps(a, {rng.randint(0, 5)}))",
    ])
    a = destination(rng, cast_shape(rng))
    if rng.random() < 0.15:
        return f"{rng.choice(SUBCLASSES)}a = np.asarray({a}).view(A)\n{use}"
    return f"a = {a}\n{use}"


def long_casts(rng):
    """Casts of more elements than NumPy converts at once, of which one may be an error."""
    n = rng.choice([129, 200, 300])
    dtype, usual, other = rng.choice([
        ("U", "'1'", "'x'"),
        ("S", "b'1'", "b'x'"),
        ("T", "'1'", "'x'"),
        ("O", "1", "'x'"),
        ("U7", "'2000'", "'é'"),
        ("S7", "b'2000'", r"b'\xff'"),
        (">U4", "'1.5'", "'nat'"),
        ("f8", "1.0", "1e300"),
        ("M8[D]", "'2000'", "'0001'"),
    ])
    a = f"np.resize(np.array([{usual}] * {rng.randrange(n)} + [{other}], {dtype!r}), {n})"
    a = rng.choice([a, a, f"unaligned({a})", f"np.repeat({a}, 2)[::2]"])
    kind = rng.choice(["i4", "f4", "f8", "c8", "S3", "S4", "U2", "T", "O", "M8[s]", "m8[ns]", "?", "u1"])
    b, part = rng.choice([(n, ""), (n, ""), (2 * n, "[::2]"), (n, "[::-1]")])
    return f"b = np.zeros({b}, {v.swapped(rng, kind)!r})\nb{part}[...] = {a}\nb"


# Numbers with few digits, also as text, which every type for floating-point numbers can hold or
# rounds to the same number.
SHORT_NUMBERS = ["0", "-0.0", "1", "1.5", "-2.25", "3", "100", "-129", "255", "np.nan", "np.inf", "-np.inf"]
LONG_NUMBERS = ["65504", "65520", "2.0**-24", "2.0**-149", "2.0**31", "-(2.0**63)", "2.0**64", "1e300", "-1e-300"]


def long_doubles(rng):
    """Uses of long double that must not show that it is as large and as precise as `double`.

    `known.py` tolerates less in code with the comment `# exact`.
    """
    g = v.swapped(rng, rng.choice(["f8", "c16"])).replace("f8", "g").replace("c16", "G")
    number = lambda: rng.choice([*SHORT_NUMBERS, *LONG_NUMBERS])
    numbers = f"[{', '.join(number() for _ in range(rng.randint(0, 3)))}]"
    if g[-1] == "G" and rng.random() < 0.5:
        numbers += " + [1j, complex(-1.5, np.inf)]"
    short = f"[{', '.join(rng.choices(SHORT_NUMBERS, k=2))}]"
    shape = v.shape(rng, 1)
    other = rng.choice(["?", *v.FLOATS, *v.COMPLEX, "O", "i4,f8", "M8[s]", "m8[D]"])
    # Neither `f8` nor a complex type, which makes `np.promote_types` look for the next size.
    different = rng.choice([*v.INTEGERS, "?", "f2", "f4", *v.OTHERS])
    text = rng.choice(["S", "U", "S3", "U9", "T"])
    in_range = [text for text in ANYTHING if text != "10**400"]
    value = rng.choice([*in_range, *SHORT_NUMBERS, *map(repr, INTEGERS_AS_TEXT)])
    options = v.keywords(rng, casting=(0.3, casting(rng)), order=(0.1, order(rng)))
    a = f"np.array({numbers}, {g!r})"
    return rng.choice([
        f"{a}.astype({other!r}{options})",
        f"np.array({rng.choice(['[0, 1, 100, -3]', '[1.5, 2.25]', '7'])}, {g!r}).astype({rng.choice(v.INTEGERS)!r}{options})",
        f"np.array({short}, {g!r}).astype({text!r}{options})",
        f"np.array({short}, {text!r}).astype({g!r}{options}).astype('c16')",
        f"np.array({numbers}, 'c16').astype({other!r}).astype({g!r}{options}).astype('c16')",
        f"{v.array(rng, rng.choice([*v.NUMBERS, 'O', 'S3']), shape)}.astype({g!r}{options}).astype('c16')",
        f"a = np.zeros(2, {g!r})\na[...] = {value}\na.astype('c16')",
        f"a = np.zeros(3, {rng.choice([*v.FLOATS, *v.COMPLEX, 'O'])!r})\nnp.copyto(a, np.array({number()}, {g!r}))\na",
        f"np.dtype({g!r}).type({value}) == 1",
        f"np.can_cast({g!r}, {different!r}, {casting(rng)})",
        f"np.can_cast({different!r}, {g!r}, {casting(rng)})",
        f"np.promote_types({g!r}, {different!r}).char",
        f"np.result_type({g!r}, {rng.choice(v.INTEGERS)!r}, {rng.choice(SHORT_NUMBERS)}).char",
        f"np.min_scalar_type(np.array({number()}, {g!r})).char",
        f"np.array([np.longdouble({number()}), {number()}]).astype('c16')",
        f"np.array([({number()}, 2)], [('a', {g!r}), ('b', 'i2')]).astype([('a', 'c8'), ('b', {g!r})])['b'].astype('c16')",
        f"np.full({shape}, {number()}, {g!r}).astype('c16')",
        f"np.fromiter({numbers}, {g!r}).astype('c16')",
        f"np.arange({rng.choice(['3', '1, 7, 2', '0, 2, 0.5', '-1.5, 4'])}, dtype={g!r}).astype('c16')",
        f"np.linspace(0, {rng.choice(['1, 5', '-3, 4', '8, 9'])}, dtype={g!r}).astype('c16')",
        f"np.frombuffer({a}.tobytes(), {g!r}).astype('c16')",
        f"import pickle\npickle.loads(pickle.dumps({a}, {rng.randint(0, 5)})).astype('c16')",
        f"np.array(memoryview({a})).astype('c16')",
        f"{a}.byteswap().view({g!r}).byteswap(True).astype('c16')",
        f"[complex(x) for x in {a}.tolist()]",
    ]) + "\n# exact"


SAME_SIZE = [
    ["i1", "u1", "V1"],
    ["i2", "u2", "f2"],
    ["i4", "u4", "f4", "V4"],
    ["i8", "u8", "f8", "c8", "M8[s]", "m8[D]"],
    ["c16", "V16"],
]


def overlapping(rng):
    """Casts between two views of the same memory."""
    kinds = rng.choice(SAME_SIZE)
    first, second = (v.swapped(rng, rng.choice(kinds)) for _ in range(2))
    shape = rng.choice([(8,), (150,), (3, 3), (2, 4), (2, 2, 2)])
    parts = [("[::-1]", "[...]"), ("[1:]", "[:-1]"), ("[::2]", f"[:{(shape[0] + 1) // 2}]")]
    if len(shape) > 1:
        parts += [("[..., ::-1]", "[...]"), ("[..., 1:]", "[..., :-1]")]
    if shape == (3, 3):
        parts += [("[...]", ".T"), ("[::-1]", ".T")]
    to, by = rng.choice(parts)
    if by != ".T" and rng.random() < 0.5:
        to, by = by, to
    return (
        f"m = np.arange({math.prod(shape)} * np.dtype({first!r}).itemsize).astype('u1')\n"
        f"a = m.view({first!r}).reshape({shape})\nb = m.view({second!r}).reshape({shape})\n"
        f"{rng.choice([f'np.copyto(a{to}, b{by}, {"'unsafe'"})', f'a{to} = b{by}'])}\nm"
    )


def windows(rng):
    """Changes of an array whose elements share bytes with each other."""
    sizes = {"i2": 2, "i4": 4, "f8": 8, "c8": 8, "U2": 8, "S3": 3, "M8[s]": 8, "i2,f4": 6}
    dtype, size = rng.choice(list(sizes.items()))
    dtype = v.swapped(rng, dtype)
    if rng.random() < 0.15:
        formats = rng.choice([["i4", "i2"], ["i2", "i4"]])
        dtype, size = {"names": ["a", "b"], "formats": formats, "offsets": [0, 1]}, 5
    shape = rng.choice([(3,), (4,), (2, 3), (3, 2), (2, 2, 2)])
    strides = tuple(rng.choice([0, 1, 2, 3, 4, size, size, 2 * size, -1, -2, -size]) for _ in shape)
    use = rng.choice([
        "a.byteswap(True)",
        "a.byteswap()",
        f"a.astype({target_dtype(rng)}{', ' + order(rng) if rng.random() < 0.5 else ''})",
        f"a[...] = np.arange({math.prod(shape)}).reshape({shape}).astype(a.dtype)",
        f"np.copyto(a, np.arange({shape[-1]}), 'unsafe')",
        "a.fill(1)",
    ])
    return (
        f"m = np.arange(150, dtype='u1')\n"
        f"a = np.ndarray({shape}, {dtype!r}, m, 60, {strides})\nb = {use}\nm"
    )


# Conversions to arrays -------------------------------------------------------

PYTHON_SUBCLASSES = [
    ("int", "3"), ("float", "2.5"), ("complex", "1j"), ("str", "'ab'"), ("bytes", "b'a'"), ("bytes", "b'abc'"),
    ("list", "[1]"), ("tuple", "(1, 2)"), ("np.float64", "1.5"), ("np.str_", "'xy'"), ("np.void", "b'ab'"),
]  # fmt: skip
# What can be next to each other in a list without making everything an object.
FAMILIES = {
    "integers": lambda rng: rng.choice(
        [str(rng.randint(-9, 9)), str(rng.choice(v.EDGES)), v.scalar(rng, v.INTEGERS)]
    ),
    "numbers": v.number,
    "floats": lambda rng: rng.choice([rng.choice(v.FLOAT_EDGES), v.scalar(rng, v.FLOATS), "1"]),
    "booleans": lambda rng: rng.choice([*BOOLS, "np.True_", "1"]),
    "strings": lambda rng: rng.choice(
        [repr(rng.choice(v.WORDS)), repr(rng.choice(NUMBERS_AS_TEXT)), "np.str_('abc')", r"'x\0'"]
    ),
    "bytes": lambda rng: rng.choice(["b''", "b'a'", "b'abc'", "np.bytes_(b'xy')", r"b'\xff'", r"b'a\0'"]),
    "texts": lambda rng: rng.choice(["'a'", "b'bcd'", "np.str_('ef')", "1", "2.5", "None", "'é'"]),
    "dates": lambda rng: rng.choice(
        ["np.datetime64('2000-01-01')", "np.datetime64('NaT')", "np.datetime64('2000-01-01T12', 'h')",
         "np.datetime64(5, 'ns')", f"{DATE}(2000, 1, 2)", f"{DATETIME}(2000, 1, 2, 3, 4, 5, 6)", "'2000-01-01'"]
    ),  # fmt: skip
    "durations": lambda rng: rng.choice(
        ["np.timedelta64(1, 'D')", "np.timedelta64(3, 'h')", "np.timedelta64('NaT')", "np.timedelta64(7)",
         f"{TIMEDELTA}(1, 2, 3)", "1"]
    ),  # fmt: skip
    "subclasses": lambda rng: "type('A', ({},), {{}})({})".format(*rng.choice(PYTHON_SUBCLASSES)),
    "voids": lambda rng: rng.choice(
        ["np.void(b'abc')", "np.void(b'')", "np.zeros((), 'i4,f8')[()]", "np.void(3)", "(1, 2.5)"]
    ),
    "anything": anything,
}


def nested(rng, family=None, shape=None):
    """Nested sequences with elements of one family, some of them arrays, and sometimes ragged."""
    family = family or rng.choice(list(FAMILIES))
    element = lambda: FAMILIES[family](rng)
    if shape is None:
        shape = v.shape(rng, rng.choice([0, 1, 1, 1, 2, 2, 3]), 3)
        if shape and shape[0] > 5:
            shape = (4, *shape[1:])

    def sequence(shape):
        if not shape:
            return element()
        if rng.random() < 0.06:
            return other_sequence(rng, shape, element)
        if rng.random() < 0.04:
            shape = rng.choice([(shape[0] + 1, *shape[1:]), shape[1:], (*shape, 1), (*shape, 0)])
            return sequence(shape) if len(shape) < 4 else element()
        items = [sequence(shape[1:]) for _ in range(shape[0])]
        if rng.random() < 0.2:
            return f"({', '.join(items)}{',' if len(items) == 1 else ''})"
        return f"[{', '.join(items)}]"

    return sequence(shape)


def other_sequence(rng, shape, element):
    """Something that is no list but counts as one, or looks as if it could."""
    data = v.nested(rng, shape, element)
    n = shape[0]
    return rng.choice([
        lambda: v.array(rng, rng.choice(v.NUMBERS), shape),
        lambda: f"np.array({data})",
        lambda: f"list({data})",
        lambda: f"range({n})",
        lambda: f"memoryview(np.zeros({shape}, {v.dtype(rng, swapped=0)}))",
        lambda: f"iter({data})",
        lambda: f"__import__('collections').deque({data})",
        lambda: f"dict.fromkeys(range({n}))",
        lambda: f"set(range({n}))",
        lambda: f"__import__('array').array({rng.choice('bBhHiIlLqQfd')!r}, range({n}))",
        lambda: f"bytearray({n})",
        lambda: f"np.zeros({shape}).flat",
        lambda: f"np.ma.zeros({shape})",
        lambda: f"np.matrix(np.zeros((2, {n})))",
    ])()


# A class of objects that have some of the methods below.
ARRAY_LIKE = "class A:\n    def __init__(self, value):\n        self.value = value\n"
METHODS = [
    "def __array__(self, dtype=None, copy=None):\n        return np.array(self.value, dtype=dtype, copy=copy)",
    "def __array__(self, dtype=None, copy=None):\n        print(dtype, copy)\n        return np.asarray(self.value)",
    "def __array__(self, dtype=None):\n        return np.asarray(self.value, dtype)",
    "def __array__(self):\n        return np.asarray(self.value)",
    "def __array__(self, dtype=None, copy=None):\n        return self.value",
    "def __array__(self, *args, **kwargs):\n        raise RuntimeError('no array')",
    "__array__ = None",
    "__array__ = property(lambda self: lambda *args, **kwargs: np.asarray(self.value))",
    "__array_interface__ = property(lambda self: self.value.__array_interface__)",
    "__array_interface__ = property(lambda self: self.value)",
    "__array_struct__ = property(lambda self: self.value.__array_struct__)",
    "__array_struct__ = property(lambda self: self.value)",
    "def __buffer__(self, flags):\n        return memoryview(np.asarray(self.value))",
    "def __len__(self):\n        return len(self.value)\n    def __getitem__(self, i):\n        return self.value[i]",
    "def __len__(self):\n        return len(self.value)\n    def __getitem__(self, i):\n        raise KeyError(i)",
    "def __len__(self):\n        raise RuntimeError('no')\n    def __getitem__(self, i):\n        return self.value[i]",
    "def __len__(self):\n        return 3\n    def __getitem__(self, i):\n        return self.value[i]",
    "def __iter__(self):\n        return iter(self.value)",
    "def __float__(self):\n        return 2.5",
    "def __int__(self):\n        return 7",
    "def __index__(self):\n        return 7",
    "def __complex__(self):\n        return 1j",
    "def __float__(self):\n        return 'a'",
    "def __str__(self):\n        return 'text'",
    "def __bool__(self):\n        raise RuntimeError('no truth')",
    "def __array__(self, dtype=None, copy=None):\n        return np.asarray(self.value)\n    __array_priority__ = 5",
    "def __getattr__(self, name):\n        raise RuntimeError(name)",
    "def __array_function__(self, f, types, args, kwargs):\n        return f.__name__, args[0], sorted(kwargs)",
    "__array_function__ = None",
]


def interface(rng):
    """A dictionary as `__array_interface__` has it, maybe with mistakes."""
    entries = {
        "version": "3",
        "typestr": repr(rng.choice(["<i4", "|u1", ">i2", "<f8", "|S2", "|V4", "<M8[s]", "|b1"])),
        "shape": rng.choice(["(2,)", "()", "(1, 2)", "(0,)"]),
        "data": rng.choice(["bytearray(range(16))", "bytes(range(16))", "np.arange(4.0)"]),
    }
    if rng.random() < 0.3:
        entries["strides"] = rng.choice(["None", "(4,)", "(1,)", "()", "(8, 4)"])
    if rng.random() < 0.2:
        entries["descr"] = rng.choice(["[('', '|V4')]", "[('a', '<i2'), ('b', '<i2')]", "None", "1"])
    if rng.random() < 0.2:
        entries["offset"] = rng.choice(["0", "4", "'a'"])
    if rng.random() < 0.25:
        name = rng.choice(list(entries))
        if rng.random() < 0.5:
            del entries[name]
        else:
            wrong = ["None", "1", "'x'", "[2]", "(2.5, False)", "(2.5,)", "b'<i4'", "(None, True)"]
            entries[name] = rng.choice(wrong)
    return "{" + ", ".join(f"{name!r}: {value}" for name, value in entries.items()) + "}"


def array_like(rng):
    """The definition of a class, and an object of it, maybe inside of a list."""
    methods = rng.sample(METHODS, rng.choice([1, 1, 1, 2]))
    shape = v.shape(rng, rng.randint(0, 2))
    if any("self.value.__array_" in method for method in methods):
        # Not of text, which NumPy takes for longer than it is.
        kinds = [*v.NUMBERS, "S3", "V4", *v.TIMES, *v.STRUCTS]
        value = v.array(rng, rng.choice(kinds), shape)
    elif any("lambda self: self.value)" in method for method in methods):
        value = interface(rng)
    else:
        value = rng.choice([nested(rng), v.array(rng, rng.choice([*v.NUMBERS, *v.OTHERS]), shape)])
    value = f"A({value})"
    if rng.random() < 0.3:
        value = rng.choice([f"[{value}, {value}]", f"[{value}, 1]", f"[[{value}]]", f"({value},)"])
    return ARRAY_LIKE + "".join(f"    {method}\n" for method in methods), value


def convertible(rng):
    """The definition of a class or nothing, and something to make an array of."""
    chosen = rng.random()
    if chosen < 0.6:
        return "", nested(rng)
    if chosen < 0.8:
        return array_like(rng)
    if chosen < 0.92:
        a = v.array(rng, rng.choice([*v.NUMBERS, *v.OTHERS]), v.shape(rng))
        return ("", a) if rng.random() < 0.8 else (rng.choice(SUBCLASSES), f"np.asarray({a}).view(A)")
    others = ["np.matrix([[1, 2]])", "np.ma.array([1, 2], mask=[0, 1])", "np.zeros(2, 'i4,f8').view(np.recarray)"]
    return "", rng.choice([v.scalar(rng), v.any_scalar(rng), anything(rng), *others])


def wanted_dtype(rng):
    """The dtype argument of a conversion: more often one that can work."""
    return rng.choice([
        lambda: v.dtype(rng, [*v.NUMBERS, "O", "S", "U", "S3", "U2", "T"]),
        lambda: v.dtype(rng, [*v.NUMBERS, *v.OTHERS]),
        lambda: rng.choice(["float", "int", "object", "str", "bytes", "bool", "complex"]),
        lambda: target_dtype(rng),
    ])()


CONVERSIONS = """
    array array array array array array asarray asarray asanyarray ascontiguousarray
    asfortranarray require asarray_chkfinite
""".split()
REQUIREMENTS = [
    "'C'", "'F'", "'A'", "'W'", "'O'", "'E'", "['C', 'W']", "['F', 'O']", "['C', 'F']", "'X'", "None",
    "['ALIGNED', 'WRITEABLE']", "['E', 'A']",
]  # fmt: skip


def conversions(rng):
    definition, a = convertible(rng)
    name = rng.choice(CONVERSIONS)
    options = {"dtype": (0.4, wanted_dtype(rng))}
    if name in ("array", "asarray", "asanyarray"):
        like = ["np.zeros(1)", "None", "1", "A(1)" if "class A:" in definition else "[1]"]
        options["copy"] = (0.25, usually(rng, [*BOOLS, "None"], ["1", "0", "'a'", "np._CopyMode.NEVER", "2"], 0.1))
        options["order"] = (0.15, order(rng))
        options["like"] = (0.03, rng.choice(like))
    if name == "array":
        options["subok"] = (0.1, usually(rng, BOOLS, ["None", "'a'"]))
        options["ndmin"] = (0.15, usually(rng, list("01234"), ["-1", "65", "64", "None", "1.5"]))
        options["ndmax"] = (0.06, usually(rng, list("0123"), ["-1", "65", "None"]))
    if name in ("asarray", "asanyarray"):
        options["device"] = (0.03, device(rng))
    if name == "require":
        options["requirements"] = (0.8, rng.choice(REQUIREMENTS))
    if name == "asarray_chkfinite":
        options["order"] = (0.2, order(rng))
    call = f"np.{name}(a{v.keywords(rng, **options)})"
    if rng.random() < 0.2:
        call = f"b = {call}\n(b is a, isinstance(a, np.ndarray) and np.shares_memory(a, b))"
    return f"{definition}a = {a}\n{call}"


# Creation of arrays ----------------------------------------------------------

CREATIONS = """
    full full full_like full_like ones zeros empty zeros_like ones_like empty_like eye identity
    arange arange arange linspace linspace logspace geomspace geomspace vander tri meshgrid
    fromiter fromiter frombuffer frombuffer fromfunction indices ndarray
""".split()


def shape_argument(rng):
    shape = v.shape(rng, rng.choice([0, 1, 1, 2, 2, 3]))
    n = rng.randint(0, 5)
    return usually(
        rng,
        [str(shape), str(list(shape)), f"np.array({list(shape)}, int)", str(n), f"np.int8({n})"],
        ["-1", "(2, -1)", "None", "2.0", "'a'", "(2, 'a')", "(1,) * 65", "2**63", "(2**40, 2**40)", "[[1]]",
         "(np.int8(2), True)"],
        0.08,
    )  # fmt: skip


def small(rng):
    """A number of rows or columns."""
    return usually(rng, [*map(str, range(6)), "np.int8(3)"], ["-1", "2.0", "None", "'a'", "True"], 0.08)


def creations(rng):
    name = rng.choice(CREATIONS)
    dtype = wanted_dtype(rng)
    like = {"like": (0.04, rng.choice(["np.zeros(1)", "None", "1"]))}
    common = {"dtype": (0.4, dtype), "order": (0.2, order(rng)), "device": (0.03, device(rng))}
    k = usually(rng, list(map(str, range(-6, 7))), ["1.5", "None", "2**63"], 0.08)
    diagonal = {"M": (0.5, small(rng)), "k": (0.5, k)}
    if name in ("ones", "zeros", "empty"):
        return cleared(name, f"np.{name}({shape_argument(rng)}{v.keywords(rng, **common, **like)})")
    if name == "full":
        return f"np.full({shape_argument(rng)}, {fill_value(rng)}{v.keywords(rng, **common, **like)})"
    if name.endswith("_like"):
        prototype = v.array(rng, rng.choice([*v.NUMBERS, *v.OTHERS]), v.shape(rng), 0.9)
        prototype = usually(rng, [prototype], [nested(rng), "np.matrix([[1, 2]])"], 0.4)
        definition = ""
        if rng.random() < 0.1:
            definition, prototype = rng.choice(SUBCLASSES), f"np.asarray({prototype}).view(A)"
        value = f", {fill_value(rng)}" if name == "full_like" else ""
        options = v.keywords(rng, **common, subok=(0.15, rng.choice(BOOLS)), shape=(0.25, shape_argument(rng)))
        return definition + cleared(name, f"np.{name}({prototype}{value}{options})")
    if name == "eye":
        return f"np.eye({small(rng)}{v.keywords(rng, **diagonal, **common, **like)})"
    if name == "tri":
        return f"np.tri({small(rng)}{v.keywords(rng, **diagonal, dtype=(0.4, dtype), **like)})"
    if name == "identity":
        return f"np.identity({small(rng)}{v.keywords(rng, dtype=(0.5, dtype), **like)})"
    if name == "arange":
        limits = ", ".join(range_argument(rng) for _ in range(rng.choice([1, 2, 2, 3, 3, 3])))
        return f"np.arange({limits}{v.keywords(rng, dtype=(0.35, dtype), device=(0.02, device(rng)), **like)})"
    if name in ("linspace", "logspace", "geomspace"):
        return spaced(rng, name, dtype)
    if name == "vander":
        numbers = nested(rng, rng.choice(["integers", "numbers", "booleans"]), v.shape(rng, 1)[:1])
        x = rng.choice([numbers, v.array(rng, rng.choice(v.NUMBERS), v.shape(rng, rng.choice([1, 1, 1, 2])))])
        return f"np.vander({x}{v.keywords(rng, N=(0.6, small(rng)), increasing=(0.4, rng.choice(BOOLS)))})"
    if name == "meshgrid":
        shapes = [v.shape(rng, rng.choice([0, 1, 1, 1, 2]), 3) for _ in range(rng.randint(0, 3))]
        axes = "".join(f"{v.array(rng, rng.choice(v.NUMBERS), shape)}, " for shape in shapes)
        options = v.keywords(
            rng,
            indexing=(0.5, usually(rng, ["'xy'", "'ij'"], ["'yx'", "None"])),
            sparse=(0.4, "True"),
            copy=(0.4, "False"),
            other=(0.01, "1"),
        )
        return f"np.meshgrid({axes}{options[2:]})"
    if name == "fromiter":
        items = ", ".join(rng.choice([v.number(rng), v.number(rng), anything(rng)]) for _ in range(rng.randint(0, 6)))
        iterable = rng.choice([
            f"[{items}]", f"iter([{items}])", f"(x for x in [{items}])", f"range({rng.randint(0, 9)})", "5", "'abc'",
            "[(1, 2), (3, 4)]", "np.arange(3)",
        ])
        dtype = rng.choice([dtype, dtype, f"dtype={dtype}", "(int, 2)", "(object, (2,))"])
        count = usually(rng, ["-1", "0", "1", "2", "3"], ["10", "-2", "None", "1.5"], 0.2)
        return f"np.fromiter({iterable}, {dtype}{v.keywords(rng, count=(0.4, count), **like)})"
    if name == "frombuffer":
        size = rng.choice([0, 4, 8, 16, 24, 32])
        array = v.array(rng, rng.choice(v.NUMBERS), v.shape(rng, rng.choice([1, 1, 2])))
        memory = usually(
            rng,
            [f"bytes(range({size}))", f"bytearray(range({size}))", "memoryview(bytes(range(16)))", array],
            ["'abc'", "5", "np.float64(2)", "__import__('array').array('i', [1, 2])"],
            0.3,
        )
        count = usually(rng, ["-1", "0", "1", "2", "3"], ["100", "-2", "None", "1.5"], 0.2)
        offset = usually(rng, ["0", "1", "4", "8"], ["-1", "100", "None"], 0.2)
        options = v.keywords(rng, dtype=(0.8, dtype), count=(0.4, count), offset=(0.3, offset), **like)
        return f"np.frombuffer({memory}{options})"
    if name == "fromfunction":
        function = rng.choice(["*i: i", "i, j: i + 2 * j", "i: i", "*i: 1", "*i, x=0: x"])
        options = v.keywords(rng, dtype=(0.5, dtype), x=(0.1, "3"), **like)
        return f"np.fromfunction(lambda {function}, {shape_argument(rng)}{options})"
    if name == "indices":
        return f"np.indices({shape_argument(rng)}{v.keywords(rng, dtype=(0.5, dtype), sparse=(0.4, 'True'))})"
    return in_memory(rng)


def cleared(name, text):
    """The call of a function, whose result must not be compared before it has been filled."""
    return f"a = {text}\na[...] = np.zeros((), a.dtype)\na" if name.startswith("empty") else text


def fill_value(rng):
    return rng.choice([v.number(rng), v.number(rng), anything(rng), nested(rng)])


def in_memory(rng):
    """A call of `np.ndarray` for memory that exists already."""
    size = rng.choice([4, 8, 16, 24, 48])
    shape = rng.choice([v.shape(rng, rng.choice([0, 1, 1, 2]), 3), (size // 4,), (2, size // 8), (size,)])
    memory = [f"bytearray(range({size}))", f"bytes(range({size}))", f"np.arange({size // 4}, dtype='i4')"]
    memory = usually(rng, memory, ["None", "'abc'", "5"], 0.05)
    others = [v.dtype(rng, [*v.TIMES, *v.STRINGS, *v.STRUCTS]), "'V4'", "('i2', 2)", "'T'", "'x'"]
    steps = usually(rng, ["(4,)", "(-4,)", "(8, 4)", "(1,)", "None", "4", "(0,)"], ["'a'", "(2, 'a')", "2.5"], 0.1)
    options = v.keywords(
        rng,
        dtype=(0.7, rng.choice([v.dtype(rng), rng.choice(others)])),
        offset=(0.3, usually(rng, ["0", "1", "4", "8"], ["-1", "100", "'a'", "None"], 0.1)),
        strides=(0.3, steps),
        order=(0.2, order(rng)),
    )
    # New memory has random contents.
    return f"np.ndarray({shape}, buffer={memory}{options}){'.flags' if memory == 'None' else ''}"


LIMITS_OF_RANGES = [
    "None", "np.nan", "np.inf", "1j", "2+1j", "True", "'a'", "(1, 2)", "10**30", "[3]", "np.array(3)", "np.array([4])",
    "np.datetime64('2000-01-01')", "np.datetime64('2000-01-05')", "np.timedelta64(2, 'D')", "np.timedelta64(12, 'h')",
    "'2000-01-03'", f"{DATE}(2000, 1, 9)", f"{TIMEDELTA}(1)", "__import__('fractions').Fraction(1, 3)",
    "np.array('2000-01-01', 'M8[D]')", "1e300", "2**63", "0", "-0.0",
]  # fmt: skip
SMALL_SCALARS = [
    "np.int8(5)", "np.float32(2.5)", "np.uint8(3)", "np.float16(1.5)", "np.int64(-4)", "np.longlong(4)",
]  # fmt: skip


def range_argument(rng):
    chosen = rng.random()
    if chosen < 0.45:
        return str(rng.randint(-12, 12))
    if chosen < 0.7:
        return rng.choice(["0.5", "-0.1", "1.5", "3.0", "0.3", "7.25", "1e-3", "-2.5"])
    if chosen < 0.85:
        return rng.choice(SMALL_SCALARS) if chosen < 0.8 else v.scalar(rng, ["i1", "i2", "f2", "f4"])
    return rng.choice(LIMITS_OF_RANGES)


def spaced(rng, name, dtype):
    """`np.linspace` and the functions that are based on it."""
    options = {
        "num": (0.8, usually(rng, list(map(str, range(12))), ["-1", "2.5", "None", "np.int8(4)", "'a'"], 0.06)),
        "endpoint": (0.3, rng.choice(BOOLS)),
        "dtype": (0.3, dtype),
        "axis": (0.15, usually(rng, ["0", "-1", "1"], ["2", "None", "-3"])),
    }
    if name == "linspace":
        options["retstep"] = (0.2, "True")
        options["device"] = (0.02, device(rng))
    if name == "logspace":
        options["base"] = (0.4, rng.choice(["2", "2.0", "10", "1", "0", "-2", "[2, 3]", "np.e", "1j"]))
    return f"np.{name}({space_end(rng)}, {space_end(rng)}{v.keywords(rng, **options)})"


def space_end(rng):
    """One end of `np.linspace`: a number or an array."""
    chosen = rng.random()
    if chosen < 0.6:
        decimal = repr(round(rng.uniform(-9, 9), 1))
        return rng.choice([str(rng.randint(-9, 20)), decimal, "1e-3", "1000", "0", "1", v.number(rng)])
    if chosen < 0.8:
        shape = rng.choice([(), (1,), (2,), (2, 1), (3,)])
        return v.array(rng, rng.choice(["i4", "f4", "f8", "u1", "c16", "f2"]), shape, 0.2)
    return rng.choice(
        ["[1, 2]", "[1.0, 10.0]", "1j", "3+4j", "-1", "-1000", "np.inf", "np.nan", "None", "'a'", "[]", "True"]
    )


# Buffers ---------------------------------------------------------------------

USES_OF_BUFFERS = [
    "memoryview(a)", "memoryview(a).tolist()", "np.asarray(memoryview(a))", "np.frombuffer(a, a.dtype)", "a.data",
    "np.array(memoryview(a), copy=False)", "np.asarray(memoryview(a)[::-1])", "np.asarray(memoryview(a)[1:])",
    "np.asarray(memoryview(a)).base.obj is a", "a.data.c_contiguous, a.data.f_contiguous, a.data.contiguous",
    "memoryview(a)[0]", "memoryview(a) == a", "hash(memoryview(a))", "memoryview(a).toreadonly()",
    "np.dtype(a.data.format)", "memoryview(a[()])", "memoryview(a.flat[0])",
    "[a.__array_interface__[name] for name in ('descr', 'typestr', 'strides', 'shape', 'version')]",
]  # fmt: skip
# Not for objects and variable-width strings, whose bytes are addresses.
USES_OF_BYTES = [
    "bytes(a)", "bytearray(a)", "bytes(memoryview(a))", "memoryview(a).tobytes('F')", "memoryview(a).cast('B')",
    "bytes(a.flat[0].data)", "a.tobytes()", "a.tobytes('F')", "a.tobytes('A')", "a.tobytes('K')", "a.tobytes('X')",
]  # fmt: skip
# The parts of requests for a buffer: writable, format, shape, strides, C, F or any order, indirect.
BUFFER_FLAGS = [0x1, 0x4, 0x8, 0x18, 0x38, 0x58, 0x98, 0x118]


def buffers(rng):
    kinds = {views: 45, python_arrays: 15, pointer_classes: 4, structures: 16, c_arrays: 20}
    [make] = rng.choices(list(kinds), kinds.values())
    return make(rng)


def views(rng):
    dtype = rng.choice([*v.NUMBERS, *v.STRINGS, "V4", "O", "M8[s]", "m8", "T", *STRUCTS])
    dtype = v.swapped(rng, dtype) if isinstance(dtype, str) else dtype
    shape = cast_shape(rng)
    if isinstance(dtype, list) or "," in dtype:
        a = filled_struct(rng, dtype, shape)
    else:
        a = v.array(rng, dtype, shape)
    flags = rng.choice(BUFFER_FLAGS) | rng.choice([0, 0x1, 0x4, 0x5])
    uses = USES_OF_BUFFERS
    if "O" not in str(dtype) and dtype != "T":
        uses = [*uses, *USES_OF_BYTES, f"a.__buffer__({flags})", f"np.asarray(a.__buffer__({flags}))"]
    return f"a = {a}\n{rng.choice(uses)}"


def python_arrays(rng):
    """`array.array`"""
    code = rng.choice("bBuhHiIlLqQfdw")
    items = rng.choice(["[]", "[1, 2, 3]", "[0, 1]"]) if code not in "uw" else "'abc'"
    use = rng.choice([
        "np.array(a)", "np.asarray(a)", "np.frombuffer(a, a.typecode)", f"np.array(a, {v.dtype(rng)})",
        "np.array([a, a])", f"np.frombuffer(a, {v.dtype(rng)})", "np.frombuffer(a)", "np.array(a).tolist()",
    ])
    return f"import array\na = array.array({code!r}, {items})\n{use}"


def pointer_classes(rng):
    """`np.ctypeslib.ndpointer`"""
    dtype, shape = rng.choice([*v.NUMBERS, "S3", "V4", "O", "M8[s]"]), cast_shape(rng)
    options = v.keywords(
        rng,
        dtype=(0.6, repr(v.swapped(rng, dtype))),
        ndim=(0.4, str(len(shape))),
        shape=(0.3, str(shape)),
        flags=(0.4, rng.choice(["'C'", "'F,A'", "['W', 'O']", "'X'", "1", "None"])),
    )
    use = rng.choice([
        f"(p.__name__, p.from_param({v.array(rng, dtype, shape)}).value > 0)",
        "[getattr(p, name) for name in ('_dtype_', '_shape_', '_ndim_', '_flags_')]",
    ])
    return f"p = np.ctypeslib.ndpointer({options[2:]})\n{use}"


C_TYPES = """
    c_bool c_char c_wchar c_byte c_ubyte c_short c_ushort c_int c_uint c_long c_ulong c_longlong
    c_ulonglong c_float c_double c_void_p c_char_p py_object c_int32 c_uint16 c_size_t
""".split()
C_VALUES = {
    "c_char": "b'a', b'b'",
    "c_wchar": "'a', 'b'",
    "c_void_p": "1, None",
    "c_char_p": "b'x', None",
    "py_object": "1, 'a'",
}


def structures(rng):
    """The dtypes of structures and unions."""
    t, other = f"ctypes.{rng.choice(C_TYPES)}", f"ctypes.{rng.choice(C_TYPES)}"
    base, fields = rng.choice([
        ("Structure", f"('a', {t}), ('b', {other} * 2), ('c', ctypes.c_double)"),
        ("Structure", f"('a', ctypes.c_byte), ('b', {t})"),
        ("Structure", "('a', ctypes.c_int, 3), ('b', ctypes.c_int, 4)"),
        ("Union", f"('a', ctypes.c_byte), ('b', {t})"),
        ("BigEndianStructure", "('a', ctypes.c_byte), ('b', ctypes.c_int32)"),
    ])
    pack = f"    _pack_ = {rng.choice([1, 2, 4])}\n" if rng.random() < 0.3 else ""
    definition = f"class S(ctypes.{base}):\n{pack}    _fields_ = [{fields}]\n"
    use = rng.choice([
        "np.dtype(S)", "np.dtype(S * 3)", "np.asarray((S * 2)())", "np.array(S())", "np.dtype(ctypes.POINTER(S))",
        "np.dtype(S())", "np.ctypeslib.as_array((S * 2)())", "np.dtype((S * 2) * 3)", "bytes(np.zeros(2, S))",
    ])
    return f"import ctypes\n{definition if rng.random() < 0.85 else f'S = {t}{chr(10)}'}{use}"


def c_arrays(rng):
    """Arrays of ctypes, and what `np.ctypeslib` and `ndarray.ctypes` make of arrays."""
    name = rng.choice(C_TYPES)
    t = f"ctypes.{name}"
    a = f"a = ({t} * 2)({C_VALUES.get(name, '1, 0')})\n"
    shape = rng.choice(["(2,)", "(1, 2)", "None", "2"])
    array = v.array(rng, rng.choice([*v.NUMBERS, "S3", "V4", "M8[s]"]), cast_shape(rng))
    size = "a.nbytes if a.flags.c_contiguous else 0"
    return "import ctypes\n" + rng.choice([
        f"{a}np.array(a)",
        f"{a}b = np.asarray(a)\nb[0] = b[1]\n(b, b.base is a, bytes(a))",
        f"{a}np.ctypeslib.as_array(a)",
        f"{a}np.ctypeslib.as_array(ctypes.cast(a, ctypes.POINTER({t})), {shape})",
        f"np.asarray((({t} * 2) * 2)())",
        f"np.array({t}())",
        f"np.array([{t}(), {t}()])",
        f"np.ctypeslib.as_ctypes({array})[:]",
        f"repr(np.ctypeslib.as_ctypes_type({v.description(rng, 1)}))",
        f"a = {array}\n(a.ctypes.shape[:], a.ctypes.strides[:], a.ctypes.shape_as(ctypes.c_short)[:])",
        f"a = {array}\na.ctypes.data == a.__array_interface__['data'][0], a.ctypes.data_as({t}) is None",
        f"a = {array}\nctypes.string_at(a.ctypes.data, {size})",
        "np.ctypeslib.c_intp(3)",
        f"np.ctypeslib.load_library({rng.choice(['libm.so.6', 'libm', 'nothing'])!r}, '/lib/x86_64-linux-gnu').abs(-3)",
    ])
