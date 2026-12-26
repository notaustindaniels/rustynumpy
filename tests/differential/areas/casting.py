"""Dtypes, casts, and the functions that make arrays from something else.

Each section below makes code about one subject:

* ``dtypes``: `np.dtype` with everything it accepts, and all that a dtype can do;
* ``relations``: questions about types, such as `np.can_cast` and `np.result_type`;
* ``casts``: `astype` between all pairs of dtypes, and `np.copyto`;
* ``conversions``: `np.array` and its variants with nested sequences, scalars and objects that
  support one of the protocols;
* ``creations``: `np.full`, `np.arange`, `np.linspace`, `np.fromiter` and so on;
* ``buffers``: the memory of arrays in `memoryview`, `bytes`, `array.array` and `ctypes`.
"""

import math

import values as v

CASTING = ["'no'", "'equiv'", "'safe'", "'same_kind'", "'unsafe'", "'same_value'"]
ORDERS = ["'C'", "'F'", "'A'", "'K'", "None", "'c'"]


def case(rng):
    section = rng.choices(
        [dtypes, relations, casts, conversions, creations, buffers], [20, 12, 25, 22, 13, 8]
    )[0]
    return section(rng)


def option(rng, choices, wrong, probability=0.03):
    """One of the choices, or sometimes a wrong one."""
    return rng.choice(wrong if rng.random() < probability else choices)


def casting(rng):
    return option(rng, CASTING, ["'safest'", "0", "None", "'unsafe '", "b'safe'"])


def order(rng):
    return option(rng, ORDERS, ["'X'", "'CF'", "1", "b'C'", "''"])


# Dtypes ----------------------------------------------------------------------

ATTRIBUTES = """
    type kind char num str name byteorder itemsize alignment flags hasobject isnative isbuiltin
    isalignedstruct names fields subdtype shape ndim base descr metadata
""".split()
BYTE_ORDERS = ["", "'S'", "'<'", "'>'", "'='", "'|'", "'big'", "'little'", "'native'", "'N'", "'I'", "'swap'", "'L'"]


def dtypes(rng):
    chosen = rng.random()
    options = v.keywords(
        rng,
        align=(0.2, option(rng, ["True", "False", "np.True_"], ["1", "0", "'a'", "None", "[]"])),
        copy=(0.05, option(rng, ["True", "False", "1"], ["'a'", "None", "[]", "np.zeros(2)"])),
        metadata=(0.06, option(rng, ["{'a': 1}", "{}", "{1: 'b', 'a': 2}"], ["None", "[]", "1"])),
    )
    made = f"np.dtype({v.description(rng)}{options})"
    if chosen < 0.25:
        return made
    if chosen < 0.45:
        chosen = rng.sample(ATTRIBUTES, 3)
        return f"d = {made}\n({', '.join(f'd.{name}' for name in chosen)}, str(d), repr(d))"
    if chosen < 0.55:
        order = option(rng, BYTE_ORDERS, ["'x'", "1", "None", "''", "'<>'"])
        return f"{made}.newbyteorder({order})"
    if chosen < 0.7:
        return f"d = {made}\n" + rng.choice([
            "len(d), bool(d), hash(d) == hash(np.dtype(d.str))",
            f"d[{rng.choice(['0', '-1', '1', '5', repr('a'), repr('f0'), repr('t'), 'None', '1.5', 'np.int8(0)'])}]",
            f"d[{rng.sample(['a', 'b', 'c', 'f0', 't'], rng.randint(0, 3))}]",
            f"d * {rng.choice(['0', '1', '2', '-1', '1.5', 'np.int8(2)', '2**40'])}",
            "2 * d",
            "import pickle\n[pickle.loads(pickle.dumps(d, protocol)) for protocol in range(6)]",
            "d.__reduce__()[1:]",
            "import copy\n(copy.copy(d), copy.deepcopy(d), copy.copy(d) is d)",
            f"d.names = {option(rng, [repr(rng.sample('abcdxyz', n)) for n in (0, 1, 2, 2, 3)], ['None', repr('ab'), '[1, 2]', '(1,)', repr(['a', 'a'])], 0.2)}\n(d, d.fields, hash(d) == hash(np.dtype(d.descr)))",
            "np.dtype(d) is d, np.dtype(d.descr), np.dtype(d.str)",
            "np.zeros(2, d)",
            "[name for name in dir(d) if not name.startswith('__')]",
            f"d.newbyteorder(new_order={rng.choice(BYTE_ORDERS[1:])})",
            "e = np.dtype(*d.__reduce__()[1])\ne.__setstate__(d.__reduce__()[2])\ne",
            f"del d.names\nd",
            f"d.{rng.choice(ATTRIBUTES)} = 1",
        ])
    if chosen < 0.95:
        other = rng.choice([v.description(rng), "d", "d.newbyteorder()", "d.descr", "None", "1", "'nothing'"])
        operator = rng.choice(["==", "==", "!=", "<", "<=", ">", ">="])
        return f"d = {made}\ne = {other}\nd {operator} e"
    if chosen < 0.97:
        return unpickled(rng)
    return rng.choice([
        f"d = np.dtype({v.description(rng)})\ne = np.dtype({v.description(rng)})\nd != e or hash(d) == hash(e)",
        f"import types\nnp.dtype(types.SimpleNamespace(dtype={v.description(rng)}))",
        f"import types\nnp.dtype(types.SimpleNamespace(dtype={made}))",
        f"import types\nnp.dtype(types.SimpleNamespace(__numpy_dtype__={made}, dtype=1))",
        f"class A:\n    dtype = {made}\nnp.dtype(A), np.dtype(A())",
        f"class A(np.void):\n    dtype = {made}\nnp.dtype(A)",
        f"class A(np.{rng.choice(v.NUMPY_TYPES[:-1])}):\n    pass\nnp.dtype(A)",
        f"np.dtype({v.array(rng, rng.choice(v.NUMBERS), v.shape(rng))})",
        f"np.dtype({v.scalar(rng)})",
        f"np.dtypes.{rng.choice(v.DTYPE_CLASSES)}({rng.choice(['', '', '3', '-1', '2**31', 'None', repr('a'), '1, 2', 'size=3'])})",
        f"np.dtypes.StringDType({v.keywords(rng, coerce=(0.5, rng.choice(['True', 'False', '1', 'None'])), na_object=(0.6, rng.choice(['None', 'np.nan', repr('na'), 'float(' + repr('inf') + ')', '1', 'np._NoValue'])))[2:]})",
        f"np.dtype[{rng.choice(['np.float64', 'int, float', '()', '(int,)'])}]",
        f"np.dtype({rng.choice(['', 'align=True', 'dtype=' + v.description(rng), v.description(rng) + ', True', v.description(rng) + ', False, True', repr('i4') + ', x=1', repr('i4') + ', 0, 0, {}, 1'])})",
    ])


def unpickled(rng):
    """Calls `__setstate__` with what pickles of all versions have in them, or with a mistake.

    The parts must belong together, or NumPy crashes later. Therefore nothing remains of a
    dtype whose state has a mistake.
    """
    order, native = rng.choice(["'<'", "'>'", "'='", "b'>'"]), rng.choice(["'|'", "'='", "'<'"])
    names, fields = rng.choice([
        ("('a', 'b')", "'a': (np.dtype('>i4'), 0), 'b': (np.dtype('f4'), 4)"),
        ("('b',)", "'b': (np.dtype(('i2', 3)), 0, 't'), 't': (np.dtype(('i2', 3)), 0, 't')"),
        # as they come from Python 2
        ("(b'a', b'b')", "b'b': (np.dtype('S3'), 5), b'a': (np.dtype('f4'), 0)"),
    ])
    dtype, items = rng.choice([
        ("V8", ["3", native, "None", names, f"{{{fields}}}", "8", "1", "0"]),
        ("V8", ["4", native, "None", names, f"{{{fields}}}", "16", "4", "0", rng.choice(["None", "{}", "{'a': 1}"])]),
        ("i4,i4", ["2", native, "None", names, f"{{{fields}}}", "8", "1"]),
        ("V8", ["1", native, "None", f"{{-1: {names}, {fields}}}", "8", "1"]),
        ("V8", [native, "None", f"{{-1: {names}, {fields}}}", "8", "1"]),
        ("V8", ["3", native, "None", "('a',)", "{'a': (np.dtype('O'), 0)}", "8", "8", "27"]),
        ("V8", ["3", native, "(np.dtype('i4'), (2,))", "None", "None", "8", "4", "0"]),
        ("V8", ["3", native, "(np.dtype('>i2'), 2.5)", "None", "None", "4", "2", "0"]),
        ("V8", ["3", native, "None", "None", "None", "5", "1", "0"]),
        ("S3", ["3", native, "None", "None", "None", "5", "1", "0"]),
        ("U3", ["3", order, "None", "None", "None", "20", "4", "8"]),
        ("i4", ["3", order, "None", "None", "None", "-1", "-1", "0"]),
        ("f8", ["4", order, "None", "None", "None", "-1", "-1", "0", "{'a': 1}"]),
        ("O", ["3", "'|'", "None", "None", "None", "-1", "-1", "63"]),
        ("M8[s]", ["4", order, "None", "None", "None", "-1", "-1", "0", "(None, (b'D', 25, 1, 1))"]),
        ("m8", ["4", order, "None", "None", "None", "-1", "-1", "0", "({'a': 1}, ('ms', 10))"]),
    ])
    if rng.random() < 0.75:
        return f"d = np.dtype({dtype!r}, copy=True)\nd.__setstate__(({', '.join(items)}))\nd"
    wrong = {
        "version": ["5", "-1", "'a'", "2.0", "None", "2**31"],
        "order": ["'é'", "''", "'<>'", "1", "None", "b''"],
        "subarray": ["1", "(1, 2)", "('i4', 2)", "(np.dtype('i4'), 'a')", "(np.dtype('i4'), (2.5,))", "(np.dtype('i4'),)"],
        "names": ["['a', 'b']", "None", "'ab'"],
        "fields": ["None", "[]", "5"],
        "size": ["'a'", "None", "2.0", "2**70"],
        "alignment": ["'a'", "None", "1.5"],
        "flags": ["'a'", "2.5", "None"],
    }
    if len(items) >= 7:
        names = list(wrong)
        place = rng.randrange(len(items[:8]))
        items[place] = rng.choice(wrong[names[place]])
    if rng.random() < 0.2:
        items = items[: rng.randint(0, 4)]
    state = f"({', '.join(items)},)" if items else "()"
    return f"np.dtype({dtype!r}, copy=True).__setstate__({option(rng, [state], ['None', '', '1, 2', 'state=()'])})"


# Relations of types ----------------------------------------------------------


def operand(rng):
    """An argument of `np.result_type`: a dtype, an array, a scalar or a Python number."""
    return rng.choice([
        lambda: v.dtype(rng, [*v.NUMBERS, *v.OTHERS]),
        lambda: v.dtype(rng, [*v.NUMBERS, *v.OTHERS]),
        lambda: v.description(rng, 1),
        lambda: v.number(rng),
        lambda: rng.choice(["1", "2.5", "1j", "True", "300", "2**63", "2**70"]),
        lambda: v.array(rng, rng.choice([*v.NUMBERS, *v.TIMES, *v.STRINGS]), v.shape(rng, rng.randint(0, 2))),
    ])()


def relations(rng):
    name = rng.choice("""
        can_cast can_cast promote_types promote_types result_type result_type min_scalar_type
        common_type mintypecode issubdtype isdtype isscalar iscomplexobj isrealobj iscomplex isreal
        real_if_close nan_to_num finfo iinfo typename sctypeDict tables
    """.split())
    simple = [*v.NUMBERS, *v.OTHERS]
    either = lambda: v.dtype(rng, simple) if rng.random() < 0.6 else v.description(rng)
    if name == "can_cast":
        first = either() if rng.random() < 0.8 else operand(rng)
        return f"np.can_cast({first}, {either()}{v.keywords(rng, casting=(0.6, casting(rng)))})"
    if name == "promote_types":
        return f"np.promote_types({either()}, {either()})"
    if name == "result_type":
        return f"np.result_type({', '.join(operand(rng) for _ in range(rng.choice([0, 1, 2, 2, 2, 3, 4])))})"
    if name == "min_scalar_type":
        value = rng.choice([operand(rng), v.number(rng), v.number(rng), nested(rng)])
        return f"np.min_scalar_type({value})"
    if name == "common_type":
        arrays = [v.array(rng, rng.choice([*v.NUMBERS, "O"]), v.shape(rng, 1), 0) for _ in range(rng.randint(0, 3))]
        return f"np.common_type({', '.join(arrays)})"
    if name == "mintypecode":
        codes = rng.choice([repr("".join(rng.sample(v.TYPE_CODES, 3))), repr(rng.sample(v.TYPE_CODES, 2))])
        return f"np.mintypecode({codes}{v.keywords(rng, typeset=(0.3, repr(rng.choice(['GDFgdf', 'fd', 'Dd', '']))), default=(0.3, repr(rng.choice('dfD'))))})"
    if name == "issubdtype":
        second = rng.choice([either(), "np." + rng.choice(v.ABSTRACT_TYPES), "np." + rng.choice(v.NUMPY_TYPES)])
        first = rng.choice([either(), "np." + rng.choice(v.ABSTRACT_TYPES)])
        return f"np.issubdtype({first}, {second})"
    if name == "isdtype":
        kinds = ["bool", "signed integer", "unsigned integer", "integral", "real floating", "complex floating", "numeric"]
        kind = rng.choice([repr(rng.choice(kinds)), repr(tuple(rng.sample(kinds, 2))), "np.float64", "(np.int8, 'bool')", "'float'", "1", "np.dtype('i4')"])
        first = rng.choice([either(), f"np.dtype({either()})", "np.dtype('f4')", "np.int8"])
        return f"np.isdtype({first}, {kind})"
    if name in ("isscalar", "iscomplexobj", "isrealobj", "iscomplex", "isreal"):
        value = rng.choice([v.number(rng), nested(rng), v.array(rng, rng.choice([*v.NUMBERS, "O", "S3"]), v.shape(rng))])
        return f"np.{name}({value})"
    if name in ("real_if_close", "nan_to_num"):
        value = rng.choice([v.array(rng, rng.choice([*v.FLOATS, *v.COMPLEX, "i4", "O"]), v.shape(rng)), v.number(rng), nested(rng)])
        if name == "real_if_close":
            return f"np.real_if_close({value}{v.keywords(rng, tol=(0.4, rng.choice(['1', '1000', '0.1', 'None'])))})"
        number = lambda: rng.choice([v.number(rng), "None", "[1.5]", "np.nan"])
        options = v.keywords(rng, copy=(0.3, rng.choice(["True", "False"])), nan=(0.3, number()), posinf=(0.3, number()), neginf=(0.3, number()))
        return f"a = {value}\nb = np.nan_to_num(a{options})\n(a, b)"
    if name in ("finfo", "iinfo"):
        wanted = v.FLOATS + v.COMPLEX if name == "finfo" else v.INTEGERS
        value = rng.choice([v.dtype(rng, wanted), v.scalar(rng, wanted), v.scalar(rng), either(), "float", "int", "1", "2.5", "1j"])
        names = {
            "finfo": "bits dtype eps epsneg iexp machep max maxexp min minexp negep nexp nmant precision resolution smallest_normal smallest_subnormal tiny",
            "iinfo": "bits kind min max dtype key",
        }[name]
        attributes = ", ".join(f"i.{a}" for a in rng.sample(names.split(), 4))
        return f"i = np.{name}({value})\n(repr(i), str(i), {attributes})"
    if name == "typename":
        return f"np.typename({rng.choice([repr(rng.choice(v.TYPE_CODES)), repr('S1'), repr('x'), '1'])})"
    if name == "sctypeDict":
        return f"np.sctypeDict[{rng.choice([*v.TYPE_NAMES, *v.WRONG_NAMES])!r}]"
    # Without the names of long doubles, which are others.
    return rng.choice(["np.typecodes", "np.ScalarType", "[k for k in np.sctypeDict if str(k)[-3:] not in ('128', '256')]"])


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


def text_for_numbers(rng):
    return rng.choice([
        "0", "1", "-3", " 12 ", "+5", "300", "70000", "-129", "1.5", ".5", "5.", "1e5", "1e400", "-1e-400",
        "0.1", "nan", "-nan", "NaN", "inf", "-Infinity", "1j", "(1+2j)", "1+2j", "1-1e400j", "True", "False",
        "0x10", "1_000", "1__0", "", " ", "abc", "1 2", "12abc", "99999999999999999999", "-9223372036854775808",
        "18446744073709551615", "1970-01-01", "NaT", "2000-02-30", "12", "7", "\u0661", "1\t", "e5", "None",
    ])


def anything(rng):
    """An object that could be converted to a number or a date, as source code."""
    chosen = rng.random()
    if chosen < 0.35:
        return v.number(rng)
    if chosen < 0.5:
        return repr(text_for_numbers(rng))
    if chosen < 0.55:
        return repr(text_for_numbers(rng).encode())
    return rng.choice([
        "None", "'a'", "[1]", "(1, 2)", "[]", "{}", "10**30", "True", "np.nan", "1+2j", "-0.0", "10**400",
        "np.datetime64('2000-01-01')", "np.timedelta64(3, 'h')", "np.str_('5')", "np.bytes_(b'5')", "np.array(3)",
        "np.array([1, 2])", "np.zeros(1, 'i4,f8')[0]", "object", "Ellipsis", "range(2)", "b'\\xff'", "'\\udc80'",
        "__import__('datetime').date(2000, 1, 2)", "__import__('datetime').timedelta(1, 2, 3)",
        "__import__('fractions').Fraction(1, 3)", "__import__('decimal').Decimal('1.5')",
    ])


def source(rng, shape):
    """An array to cast."""
    dtype = rng.choice(EVERYTHING) if rng.random() < 0.88 else rng.choice(STRUCTS)
    if not isinstance(dtype, list) and dtype[0] in "SUTO" and rng.random() < 0.8:
        element = {
            "S": lambda: repr(text_for_numbers(rng).encode("utf-8")),
            "U": lambda: repr(text_for_numbers(rng)),
            "T": lambda: repr(text_for_numbers(rng)),
            "O": lambda: anything(rng),
        }[dtype[0]]
        if 0 in shape:
            text = f"np.zeros({shape}, {dtype!r})"
        elif dtype == "O":
            # Other functions would take sequences for more dimensions.
            items = ", ".join(element() for _ in range(math.prod(shape)))
            text = f"np.fromiter([{items}], 'O').reshape({shape})"
        else:
            if dtype[0] in "SU":
                dtype = rng.choice([dtype, dtype[0] + "20", dtype[0]])
            text = f"np.array({v.nested(rng, shape, element)}, {dtype!r})"
        return v.laid_out(rng, text, shape)
    if not isinstance(dtype, list) and dtype[0] in "iufcMmU" and rng.random() < 0.15:
        dtype = ">" + dtype
    if dtype == "T":
        return v.laid_out(rng, f"np.array({v.nested(rng, shape, lambda: v.element(rng, 'U'))}, 'T')", shape)
    if isinstance(dtype, list) or "," in dtype:
        return filled_struct(rng, dtype, shape)
    return v.array(rng, dtype, shape)


def filled_struct(rng, dtype, shape):
    """A structured array. Its bytes count from 0 upwards, unless they would be no valid elements."""
    text = f"np.zeros({shape}, {dtype!r})"
    if not {"O", "U"} & set(str(dtype)) and rng.random() < 0.7:
        text = f"np.arange({math.prod(shape)} * np.dtype({dtype!r}).itemsize).astype('u1').view({dtype!r}).reshape({shape})"
    return v.laid_out(rng, text, shape)


def target_dtype(rng):
    """The dtype argument of a cast."""
    chosen = rng.random()
    if chosen < 0.7:
        return v.dtype(rng, [*EVERYTHING, "S", "U", "V", "S20", "U20"])
    if chosen < 0.8:
        return repr(rng.choice(STRUCTS))
    if chosen < 0.88:
        return f"np.dtypes.{rng.choice(v.DTYPE_CLASSES)}"
    # NumPy writes outside of its memory if the source is a subarray and the target an empty one.
    return v.description(rng, 1, empty=False)


SUBCLASS = "class A(np.ndarray):\n    pass\n"


def writeable(rng, shape):
    """A destination for a cast, which is seldom read-only."""
    text = source(rng, shape)
    while text.startswith(("readonly(", "np.broadcast_to(")) and rng.random() < 0.9:
        text = source(rng, shape)
    return text


def casts(rng):
    shape = v.shape(rng, rng.choice([0, 1, 1, 1, 2, 2, 3]), 3)
    chosen = rng.random()
    a = source(rng, shape) if chosen < 0.72 else writeable(rng, shape)
    if chosen < 0.72:
        options = v.keywords(
            rng,
            casting=(0.2, casting(rng)),
            order=(0.15, order(rng)),
            copy=(0.15, option(rng, ["True", "False", "None"], ["np._CopyMode.IF_NEEDED", "2", "'a'"], 0.1)),
            subok=(0.1, option(rng, ["True", "False"], ["None", "2", "'a'"])),
        )
        prefix = suffix = ""
        if rng.random() < 0.08 and len(shape) > 0:
            prefix, suffix = SUBCLASS, ".view(A)"
        call = f"a.astype({target_dtype(rng)}{options})"
        if rng.random() < 0.05:
            options = v.keywords(rng, copy=(0.5, rng.choice(["True", "False"])), device=(0.2, rng.choice(["None", "'cpu'", "'gpu'"])))
            call = f"np.astype(a, {target_dtype(rng)}{options})"
        if rng.random() < 0.3:
            return f"{prefix}a = {a}{suffix}\nb = {call}\n(b is a, np.shares_memory(a, b))"
        if rng.random() < 0.05:
            how = rng.choice(["over='raise'", "invalid='raise'", "all='ignore'", "all='raise'"])
            return f"a = {a}\nwith np.errstate({how}):\n    b = {call}\nb"
        return f"{prefix}a = {a}{suffix}\n{call}"
    if chosen < 0.95:
        b = source(rng, v.broadcastable(rng, shape)) if rng.random() < 0.75 else anything(rng)
        mask = v.array(rng, rng.choice(["?", "?", "?", "i1"]), v.broadcastable(rng, shape), 0.3)
        options = v.keywords(rng, casting=(0.5, casting(rng)), where=(0.25, rng.choice([mask, mask, "True", "False", "[True]", "None"])))
        return f"a = {a}\nnp.copyto(a, {b}{options})\na"
    return f"a = {a}\n" + rng.choice([
        f"a[...] = {anything(rng)}\na",
        f"a.fill({anything(rng)})\na",
        f"a.byteswap({rng.choice(['', 'True', 'inplace=False'])})",
        f"np.copy(a{v.keywords(rng, order=(0.5, order(rng)), subok=(0.3, 'True'))})",
        f"a.copy({rng.choice(['', order(rng)])})",
        "a.tolist()",
        f"a.view({target_dtype(rng)})",
    ])


# Conversions to arrays -------------------------------------------------------

# What can be next to each other in a list without making everything an object.
FAMILIES = {
    "integers": lambda rng: rng.choice([str(rng.randint(-9, 9)), str(rng.choice(v.EDGES)), v.scalar(rng, v.INTEGERS)]),
    "numbers": lambda rng: v.number(rng),
    "floats": lambda rng: rng.choice([rng.choice(v.FLOAT_EDGES), v.scalar(rng, v.FLOATS), "1"]),
    "booleans": lambda rng: rng.choice(["True", "False", "np.True_", "1"]),
    "strings": lambda rng: rng.choice([repr(rng.choice(v.WORDS)), repr(text_for_numbers(rng)), "np.str_('abc')", "'x\\0'"]),
    "bytes": lambda rng: rng.choice([repr(rng.choice(["", "a", "abc"]).encode()), "np.bytes_(b'xy')", "b'\\xff'", "b'a\\0'"]),
    "texts": lambda rng: rng.choice(["'a'", "b'bcd'", "np.str_('ef')", "1", "2.5", "None", "'é'"]),
    "dates": lambda rng: rng.choice([
        "np.datetime64('2000-01-01')", "np.datetime64('NaT')", "np.datetime64('2000-01-01T12', 'h')", "np.datetime64(5, 'ns')",
        "__import__('datetime').date(2000, 1, 2)", "__import__('datetime').datetime(2000, 1, 2, 3, 4, 5, 6)", "'2000-01-01'",
    ]),
    "durations": lambda rng: rng.choice(["np.timedelta64(1, 'D')", "np.timedelta64(3, 'h')", "np.timedelta64('NaT')", "__import__('datetime').timedelta(1, 2, 3)", "1", "np.timedelta64(7)"]),
    "subclasses": lambda rng: rng.choice([
        f"type('A', ({base},), {{}})({value})"
        for base, value in [("int", "3"), ("float", "2.5"), ("complex", "1j"), ("str", "'ab'"), ("bytes", "b'a'"), ("bytes", "b'abc'"), ("list", "[1]"), ("tuple", "(1, 2)"), ("np.float64", "1.5"), ("np.str_", "'xy'"), ("np.void", "b'ab'")]
    ]),
    "voids": lambda rng: rng.choice(["np.void(b'abc')", "np.void(b'')", "np.zeros((), 'i4,f8')[()]", "np.void(3)", "(1, 2.5)"]),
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
    return rng.choice([
        lambda: v.array(rng, rng.choice(v.NUMBERS), shape),
        lambda: f"np.array({data})",
        lambda: f"list({data})",
        lambda: f"range({shape[0]})",
        lambda: f"memoryview(np.zeros({shape}, {v.dtype(rng, swapped=0)}))",
        lambda: f"iter({data})",
        lambda: f"__import__('collections').deque({data})",
        lambda: f"dict.fromkeys(range({shape[0]}))",
        lambda: f"set(range({shape[0]}))",
        lambda: f"__import__('array').array({rng.choice('bBhHiIlLqQfd')!r}, range({shape[0]}))",
        lambda: f"bytearray({shape[0]})",
        lambda: f"np.zeros({shape}).flat",
        lambda: f"np.ma.zeros({shape})",
        lambda: f"np.matrix(np.zeros((2, {shape[0]})))",
    ])()


ARRAY_LIKE = """class A:
    def __init__(self, value):
        self.value = value
"""
# What `__array__` and its relatives can look like.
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
    "def __len__(self):\n        raise RuntimeError('no length')\n    def __getitem__(self, i):\n        return self.value[i]",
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
            entries[name] = rng.choice(["None", "1", "'x'", "[2]", "(2.5, False)", "(2.5,)", "b'<i4'", "(None, True)"])
    return "{" + ", ".join(f"{name!r}: {value}" for name, value in entries.items()) + "}"


def wanted_dtype(rng):
    """The dtype argument of a conversion: more often one that can work."""
    return rng.choice([
        lambda: v.dtype(rng, [*v.NUMBERS, "O", "S", "U", "S3", "U2", "T"]),
        lambda: v.dtype(rng, [*v.NUMBERS, *v.OTHERS]),
        lambda: rng.choice(["float", "int", "object", "str", "bytes", "bool", "complex"]),
        lambda: target_dtype(rng),
    ])()


def conversions(rng):
    chosen = rng.random()
    if chosen < 0.2:
        methods = rng.sample(METHODS, rng.choice([1, 1, 1, 2]))
        if any("self.value.__array_" in method for method in methods):
            # Not of text, which NumPy takes for longer than it is.
            kinds = [*v.NUMBERS, "S3", "V4", *v.TIMES, *v.STRUCTS]
            value = v.array(rng, rng.choice(kinds), v.shape(rng, rng.randint(0, 2)), layout=0.6)
        elif any("lambda self: self.value)" in method for method in methods):
            value = interface(rng)
        else:
            kinds = [*v.NUMBERS, *v.OTHERS]
            value = rng.choice([nested(rng), v.array(rng, rng.choice(kinds), v.shape(rng, rng.randint(0, 2)))])
        value = f"A({value})"
        prefix = ARRAY_LIKE + "".join(f"    {method}\n" for method in methods)
        if rng.random() < 0.3:
            value = rng.choice([f"[{value}, {value}]", f"[{value}, 1]", f"[[{value}]]", f"({value},)"])
    elif chosen < 0.35:
        prefix, value = "", v.array(rng, rng.choice([*v.NUMBERS, *v.OTHERS]), v.shape(rng))
        if rng.random() < 0.15:
            prefix, value = SUBCLASS, f"{value}.view(A)"
    elif chosen < 0.42:
        prefix, value = "", rng.choice([v.scalar(rng), anything(rng), "np.matrix([[1, 2]])", "np.ma.array([1, 2], mask=[0, 1])", "np.zeros(2, 'i4,f8').view(np.recarray)"])
    else:
        prefix, value = "", nested(rng)
    name = rng.choice(["array"] * 6 + ["asarray", "asarray", "asanyarray", "ascontiguousarray", "asfortranarray", "require", "asarray_chkfinite"])
    dtype = wanted_dtype(rng)
    options = {"dtype": (0.4, dtype)}
    if name in ("array", "asarray", "asanyarray"):
        options["copy"] = (0.25, option(rng, ["True", "False", "None"], ["1", "0", "'a'", "np._CopyMode.NEVER", "2"], 0.1))
        options["order"] = (0.15, order(rng))
        options["like"] = (0.03, rng.choice(["np.zeros(1)", "None", "1", "A(1)" if "class A:" in prefix else "[1]"]))
    if name == "array":
        options["subok"] = (0.1, option(rng, ["True", "False"], ["None", "'a'"]))
        options["ndmin"] = (0.15, option(rng, ["0", "1", "2", "3", "4"], ["-1", "65", "64", "None", "1.5"]))
        options["ndmax"] = (0.06, option(rng, ["0", "1", "2", "3"], ["-1", "65", "None"]))
    if name in ("asarray", "asanyarray"):
        options["device"] = (0.03, rng.choice(["'cpu'", "None", "'gpu'"]))
    if name == "require":
        requirements = ["'C'", "'F'", "'A'", "'W'", "'O'", "'E'", "['C', 'W']", "['F', 'O']", "['C', 'F']", "'X'", "None", "['ALIGNED', 'WRITEABLE']", "['E', 'A']"]
        options["requirements"] = (0.8, rng.choice(requirements))
    if name == "asarray_chkfinite":
        options["order"] = (0.2, order(rng))
    keywords = v.keywords(rng, **options)
    call = f"np.{name}(a{keywords})"
    if rng.random() < 0.2:
        return f"{prefix}a = {value}\nb = {call}\n(b is a, isinstance(a, np.ndarray) and np.shares_memory(a, b))"
    return f"{prefix}a = {value}\n{call}"


# Creation of arrays ----------------------------------------------------------


def shape_argument(rng):
    shape = v.shape(rng, rng.choice([0, 1, 1, 2, 2, 3]))
    choices = [str(shape), str(list(shape)), str(rng.randint(0, 5)), f"np.array({list(shape)}, int)", f"np.int8({rng.randint(0, 5)})"]
    return option(rng, choices, ["-1", "(2, -1)", "None", "2.0", "'a'", "(2, 'a')", "(1,) * 65", "2**63", "(2**40, 2**40)", "[[1]]", "(np.int8(2), True)"], 0.08)


def fill_value(rng):
    return rng.choice([v.number(rng), v.number(rng), anything(rng), nested(rng)])


def creations(rng):
    name = rng.choice("""
        full full full_like full_like ones zeros empty zeros_like ones_like empty_like eye identity
        arange arange arange linspace linspace logspace geomspace geomspace vander tri meshgrid
        fromiter fromiter frombuffer frombuffer fromfunction indices ndarray
    """.split())
    dtype = wanted_dtype(rng)
    common = {"dtype": (0.4, dtype), "order": (0.2, order(rng)), "device": (0.03, rng.choice(["'cpu'", "None", "'gpu'"]))}
    like = (0.04, rng.choice(["np.zeros(1)", "None", "1"]))
    if name in ("ones", "zeros", "empty"):
        return cleared(name, f"np.{name}({shape_argument(rng)}{v.keywords(rng, **common, like=like)})")
    if name == "full":
        return f"np.full({shape_argument(rng)}, {fill_value(rng)}{v.keywords(rng, **common, like=like)})"
    if name.endswith("_like"):
        prototype = rng.choice([v.array(rng, rng.choice([*v.NUMBERS, *v.OTHERS]), v.shape(rng), 0.9), nested(rng), "np.matrix([[1, 2]])"])
        value = f", {fill_value(rng)}" if name == "full_like" else ""
        options = v.keywords(rng, **common, subok=(0.15, rng.choice(["True", "False"])), shape=(0.25, shape_argument(rng)))
        return cleared(name, f"np.{name}({prototype}{value}{options})")
    small = lambda: option(rng, [str(n) for n in range(6)] + ["np.int8(3)"], ["-1", "2.0", "None", "'a'", "True"], 0.08)
    offset = option(rng, [str(n) for n in range(-6, 7)], ["1.5", "None", "2**63", "'a'"], 0.08)
    if name == "eye":
        return f"np.eye({small()}{v.keywords(rng, M=(0.5, small()), k=(0.5, offset), **common, like=like)})"
    if name == "tri":
        return f"np.tri({small()}{v.keywords(rng, M=(0.5, small()), k=(0.5, offset), dtype=(0.4, dtype), like=like)})"
    if name == "identity":
        return f"np.identity({small()}{v.keywords(rng, dtype=(0.5, dtype), like=like)})"
    if name == "arange":
        arguments = ", ".join(range_argument(rng) for _ in range(rng.choice([1, 2, 2, 3, 3, 3])))
        return f"np.arange({arguments}{v.keywords(rng, dtype=(0.35, dtype), device=(0.02, repr('cpu')), like=like)})"
    if name in ("linspace", "logspace", "geomspace"):
        ends = [space_end(rng) for _ in range(2)]
        options = {
            "num": (0.8, option(rng, [str(n) for n in range(12)], ["-1", "2.5", "None", "np.int8(4)", "'a'"], 0.06)),
            "endpoint": (0.3, rng.choice(["True", "False"])),
            "dtype": (0.3, dtype),
            "axis": (0.15, option(rng, ["0", "-1", "1"], ["2", "None", "-3"])),
        }
        if name == "linspace":
            options["retstep"] = (0.2, "True")
            options["device"] = (0.02, "'cpu'")
        if name == "logspace":
            options["base"] = (0.4, rng.choice(["2", "2.0", "10", "1", "0", "-2", "[2, 3]", "np.e", "1j"]))
        return f"np.{name}({', '.join(ends)}{v.keywords(rng, **options)})"
    if name == "vander":
        x = rng.choice([nested(rng, rng.choice(["integers", "numbers", "booleans"]), v.shape(rng, 1)[:1]), v.array(rng, rng.choice(v.NUMBERS), v.shape(rng, rng.choice([1, 1, 1, 2])))])
        return f"np.vander({x}{v.keywords(rng, N=(0.6, small()), increasing=(0.4, rng.choice(['True', 'False'])))})"
    if name == "meshgrid":
        axes = [v.array(rng, rng.choice(v.NUMBERS), v.shape(rng, rng.choice([0, 1, 1, 1, 2]), 3)) for _ in range(rng.randint(0, 3))]
        options = v.keywords(rng, indexing=(0.5, option(rng, ["'xy'", "'ij'"], ["'yx'", "None"])), sparse=(0.4, "True"), copy=(0.4, "False"), other=(0.01, "1"))
        return f"np.meshgrid({', '.join(axes)}{options if axes else options[2:]})"
    if name == "fromiter":
        elements = ", ".join(rng.choice([v.number(rng), v.number(rng), anything(rng)]) for _ in range(rng.randint(0, 6)))
        elements = rng.choice([f"[{elements}]", f"iter([{elements}])", f"range({rng.randint(0, 9)})", f"(x for x in [{elements}])", "5", "'abc'", "[(1, 2), (3, 4)]", "np.arange(3)"])
        return f"np.fromiter({elements}, {rng.choice([dtype, dtype, 'dtype=' + dtype, '(int, 2)', '(object, (2,))'])}{v.keywords(rng, count=(0.4, option(rng, ['-1', '0', '1', '2', '3'], ['10', '-2', 'None', '1.5'], 0.2)), like=like)})"
    if name == "frombuffer":
        data = rng.choice([
            f"bytes(range({rng.choice([0, 4, 8, 16, 24, 32])}))", f"bytearray(range({rng.choice([4, 8, 16])}))", f"memoryview(bytes(range(16)))",
            v.array(rng, rng.choice(v.NUMBERS), v.shape(rng, rng.choice([1, 1, 2]))), "'abc'", "5", "np.float64(2)", "__import__('array').array('i', [1, 2])",
        ])
        return f"np.frombuffer({data}{v.keywords(rng, dtype=(0.8, dtype), count=(0.4, option(rng, ['-1', '0', '1', '2', '3'], ['100', '-2', 'None', '1.5'], 0.2)), offset=(0.3, option(rng, ['0', '1', '4', '8'], ['-1', '100', 'None'], 0.2)), like=like)})"
    if name == "fromfunction":
        function = rng.choice(["lambda *i: i", "lambda i, j: i + 2 * j", "lambda i: i", "lambda *i: 1", "lambda *i, x=0: x"])
        return f"np.fromfunction({function}, {shape_argument(rng)}{v.keywords(rng, dtype=(0.5, dtype), like=like, x=(0.1, '3'))})"
    if name == "ndarray":
        size = rng.choice([4, 8, 16, 24, 48])
        shape = rng.choice([v.shape(rng, rng.choice([0, 1, 1, 2]), 3), (size // 4,), (2, size // 8), (size,)])
        memory = option(rng, [f"bytearray(range({size}))", f"bytes(range({size}))", f"np.arange({size // 4}, dtype='i4')"], ["None", "'abc'", "5"], 0.05)
        options = v.keywords(
            rng,
            dtype=(0.7, rng.choice([v.dtype(rng), v.dtype(rng, [*v.TIMES, *v.STRINGS, *v.STRUCTS]), "'V4'", "('i2', 2)", "'T'", "'x'"])),
            offset=(0.3, option(rng, ["0", "1", "4", "8"], ["-1", "100", "'a'", "None"], 0.1)),
            strides=(0.3, option(rng, ["(4,)", "(-4,)", "(8, 4)", "(1,)", "None", "4", "(0,)"], ["'a'", "(2, 'a')", "2.5"], 0.1)),
            order=(0.2, order(rng)),
        )
        return f"np.ndarray({shape}, buffer={memory}{options})"
    return f"np.indices({shape_argument(rng)}{v.keywords(rng, dtype=(0.5, dtype), sparse=(0.4, 'True'))})"


def cleared(name, text):
    """The call of a function, whose result must not be compared before it has been filled."""
    return f"a = {text}\na[...] = np.zeros((), a.dtype)\na" if name.startswith("empty") else text


def range_argument(rng):
    chosen = rng.random()
    if chosen < 0.45:
        return str(rng.randint(-12, 12))
    if chosen < 0.7:
        return rng.choice(["0.5", "-0.1", "1.5", "3.0", "0.3", "7.25", "1e-3", "-2.5"])
    if chosen < 0.85:
        return v.scalar(rng, ["i1", "i2", "f2", "f4"]) if rng.random() < 0.3 else rng.choice(["np.int8(5)", "np.float32(2.5)", "np.uint8(3)", "np.float16(1.5)", "np.int64(-4)", "np.longlong(4)"])
    return rng.choice([
        "None", "np.nan", "np.inf", "1j", "2+1j", "True", "'a'", "(1, 2)", "10**30", "[3]", "np.array(3)", "np.array([4])",
        "np.datetime64('2000-01-01')", "np.datetime64('2000-01-05')", "np.timedelta64(2, 'D')", "np.timedelta64(12, 'h')", "'2000-01-03'",
        "__import__('datetime').date(2000, 1, 9)", "__import__('datetime').timedelta(1)", "__import__('fractions').Fraction(1, 3)",
        "np.array('2000-01-01', 'M8[D]')", "1e300", "2**63", "0", "-0.0",
    ])


def space_end(rng):
    """One end of `np.linspace`: a number or an array."""
    if rng.random() < 0.6:
        return rng.choice([str(rng.randint(-9, 20)), repr(round(rng.uniform(-9, 9), 1)), "1e-3", "1000", "0", "1", v.number(rng)])
    if rng.random() < 0.5:
        return v.array(rng, rng.choice(["i4", "f4", "f8", "u1", "c16", "f2"]), rng.choice([(), (1,), (2,), (2, 1), (3,)]), 0.2)
    return rng.choice(["[1, 2]", "[1.0, 10.0]", "1j", "3+4j", "-1", "-1000", "np.inf", "np.nan", "None", "'a'", "[]", "True"])


# Buffers ---------------------------------------------------------------------

C_TYPES = "c_bool c_char c_wchar c_byte c_ubyte c_short c_ushort c_int c_uint c_long c_ulong c_longlong c_ulonglong c_float c_double c_void_p c_char_p py_object c_int32 c_uint16 c_size_t".split()


def buffers(rng):
    simple = rng.choice([*v.NUMBERS, *v.STRINGS, "V4", "O", "M8[s]", "m8", "T", *STRUCTS])
    if simple in [*v.NUMBERS, *v.STRINGS] and rng.random() < 0.15:
        simple = v.swapped(rng, simple, 1)
    shape = v.shape(rng, rng.choice([0, 1, 1, 2, 2, 3]), 3)
    a = source_for_buffer(rng, simple, shape)
    chosen = rng.random()
    if chosen < 0.45:
        uses = [
            "memoryview(a)", "memoryview(a).tolist()", "np.asarray(memoryview(a))", "np.frombuffer(a, a.dtype)", "a.data",
            "np.array(memoryview(a), copy=False)", "m = memoryview(a)\nnp.asarray(m[::-1])", "m = memoryview(a)\nnp.asarray(m[1:])",
            "np.asarray(memoryview(a)).base.obj is a", "a.data.c_contiguous, a.data.f_contiguous, a.data.contiguous", "memoryview(a)[0]",
            "memoryview(a) == a", "hash(memoryview(a))", "memoryview(a).toreadonly()", "np.dtype(a.data.format)", "memoryview(a[()])",
            "memoryview(a.flat[0])", "[a.__array_interface__[name] for name in ('descr', 'typestr', 'strides', 'shape', 'version')]",
        ]
        if "O" not in str(simple) and simple != "T":
            # The bytes of these are addresses.
            uses += [
                "bytes(a)", "bytearray(a)", f"a.tobytes({order(rng)})", "bytes(memoryview(a))", "memoryview(a).tobytes('F')",
                "memoryview(a).cast('B')", "bytes(a.flat[0].data)",
            ]
        return f"a = {a}\n{rng.choice(uses)}"
    if chosen < 0.6:
        code = rng.choice("bBuhHiIlLqQfdw")
        initial = rng.choice(["[]", "[1, 2, 3]", "[0, 1]"]) if code not in "uw" else "'abc'"
        return f"import array\na = array.array({code!r}, {initial})\n" + rng.choice([
            "np.array(a)", "np.asarray(a)", "np.frombuffer(a, a.typecode)", f"np.array(a, {v.dtype(rng)})", "np.array([a, a])",
            f"np.frombuffer(a{v.keywords(rng, dtype=(0.5, v.dtype(rng)))})", "np.array(a).tolist()",
        ])
    prefix = "import ctypes\n"
    if chosen < 0.63:
        # The classes for structured dtypes have an address in their names.
        dtype = repr(rng.choice(["i4", ">f8", "S3", "M8[s]"])) if simple in STRUCTS else repr(simple)
        flags = rng.choice(["'C'", "'F,A'", "['W', 'O']", "'X'", "1", "None"])
        arguments = v.keywords(rng, dtype=(0.6, dtype), ndim=(0.4, str(len(shape))), shape=(0.3, str(shape)), flags=(0.4, flags))
        return f"{prefix}p = np.ctypeslib.ndpointer({arguments[2:]})\n" + rng.choice([
            f"(p.__name__, p.from_param({a}).value > 0)", "[getattr(p, name) for name in ('_dtype_', '_shape_', '_ndim_', '_flags_')]",
        ])
    name = rng.choice(C_TYPES)
    t = f"ctypes.{name}"
    values = {"c_char": "b'a', b'b'", "c_wchar": "'a', 'b'", "c_void_p": "1, None", "c_char_p": "b'x', None", "py_object": "1, 'a'"}.get(name, "1, 0")
    if chosen < 0.8:
        structure = rng.choice([
            f"class S(ctypes.Structure):\n    _fields_ = [('a', {t}), ('b', ctypes.{rng.choice(C_TYPES)} * 2), ('c', ctypes.c_double)]\n",
            f"class S(ctypes.Structure):\n    _pack_ = {rng.choice([1, 2, 4])}\n    _fields_ = [('a', ctypes.c_byte), ('b', {t})]\n",
            f"class S(ctypes.Union):\n    _fields_ = [('a', ctypes.c_byte), ('b', {t})]\n",
            f"class S(ctypes.BigEndianStructure):\n    _fields_ = [('a', ctypes.c_byte), ('b', ctypes.c_int32)]\n",
            f"class S(ctypes.Structure):\n    _fields_ = [('a', ctypes.c_int, 3), ('b', ctypes.c_int, 4)]\n",
            f"S = {t}\n",
        ])
        return prefix + structure + rng.choice([
            "np.dtype(S)", "np.dtype(S * 3)", "np.asarray((S * 2)())", "np.array(S())", "np.dtype(ctypes.POINTER(S))", "np.dtype(S())",
            "np.ctypeslib.as_array((S * 2)())", "np.dtype((S * 2) * 3)", "bytes(np.zeros(2, S))",
        ])
    return prefix + rng.choice([
        f"a = ({t} * 2)({values})\nnp.array(a)",
        f"a = ({t} * 2)({values})\nb = np.asarray(a)\nb[0] = b[1]\n(b, b.base is a, bytes(a))",
        f"a = (({t} * 2) * 2)()\nnp.asarray(a)",
        f"a = ({t} * 2)({values})\nnp.ctypeslib.as_array(a)",
        f"a = ({t} * 2)({values})\nnp.ctypeslib.as_array(ctypes.cast(a, ctypes.POINTER({t})), {rng.choice(['(2,)', '(1, 2)', 'None', '2'])})",
        f"np.array({t}())",
        f"np.array([{t}(), {t}()])",
        f"np.ctypeslib.as_ctypes({a})[:]",
        f"repr(np.ctypeslib.as_ctypes_type({v.description(rng, 1)}))",
        f"a = {a}\n(a.ctypes.shape[:], a.ctypes.strides[:], a.ctypes.data == a.__array_interface__['data'][0], a.ctypes.shape_as(ctypes.c_short)[:])",
        f"a = {a}\nctypes.string_at(a.ctypes.data, a.nbytes if a.flags.c_contiguous and not a.dtype.hasobject else 0)",
    ])


def source_for_buffer(rng, dtype, shape):
    if isinstance(dtype, list) or "," in dtype:
        return filled_struct(rng, dtype, shape)
    if dtype == "O":
        return v.laid_out(rng, f"np.full({shape}, {rng.choice(['None', '1', 'True'])}, 'O')", shape)
    if dtype == "T":
        return f"np.full({shape}, 'a', 'T')"
    return v.array(rng, dtype, shape)
