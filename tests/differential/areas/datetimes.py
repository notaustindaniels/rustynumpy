"""datetime64 and timedelta64: construction, units, arithmetic, conversions, printing, business days."""

import values as v

DATES = ["Y", "M", "W", "D"]
CLOCK = ["h", "m", "s", "ms", "us", "ns", "ps", "fs", "as"]
UNITS = DATES + CLOCK
CASTING = ["'no'", "'equiv'", "'safe'", "'same_kind'", "'unsafe'"]

# All kinds of objects that may become a date, a time or a duration, as source code.
OBJECTS = [
    "datetime.date(2020, 2, 29)", "datetime.date(1, 1, 1)", "datetime.datetime(2024, 5, 6, 7)",
    "datetime.datetime(1969, 12, 31, 23, 59, 59, 999999)", "datetime.time(3, 4)",
    "datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc)",
    "datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone(datetime.timedelta(hours=-5, minutes=-30)))",
    "datetime.timedelta(1)", "datetime.timedelta(-1, 5, 7)", "datetime.timedelta(milliseconds=1500)",
    "datetime.timedelta(weeks=3)", "datetime.timedelta.max", "datetime.timedelta.min",
    "None", "0", "1", "-7", "100", "2**31", "2**63 - 1", "-2**63", "2**63", "10**20", "True", "1.5", "np.nan", "1j",
    "'abc'", "b'2020-01'", "b'12'", "'12'", "' 5'", "'1.5'", "'-3'", "np.str_('2021-03')", "np.bytes_(b'2021')",
    "np.int8(5)", "np.uint64(7)", "np.float64(2.5)", "np.bool(True)", "np.datetime64('NaT')", "np.timedelta64('NaT')",
    "np.datetime64('2020-03-04T05:06')", "np.datetime64(5, '25us')", "np.timedelta64(5, 'D')",
    "np.timedelta64(7, 'M')", "np.timedelta64(100, 'ms')", "np.timedelta64(3)",
]  # fmt: skip
# Whatever has the attributes of a date or a duration is one. These have them.
CIVIL = {
    "year": ["2020", "2019", "-5", "1", "2**31"], "month": ["1", "2", "12", "2**32 + 1"], "day": ["1", "28", "29", "31"],
    "hour": ["0", "23"], "minute": ["0", "59"], "second": ["0", "59"], "microsecond": ["0", "999999", "5"],
}  # fmt: skip
SPAN = {"days": ["0", "3", "-7", "2**31", "2**62"], "seconds": ["0", "5", "-60", "2**31", "2**32 + 5"], "microseconds": ["0", "7", "10**6", "-2**31 - 1"]}
WRONG_NUMBERS = ["2**70", "'5'", "None", "1.5", "-1", "0", "60", "True", "np.int8(3)", "10**7"]
ZONES = [
    "None", "datetime.timezone.utc", "datetime.timezone(datetime.timedelta(seconds=30, microseconds=5))", "5",
    *(f"types.SimpleNamespace(utcoffset=lambda _: {offset})"
      for offset in ["None", "5", "datetime.timedelta(1, 5)", "datetime.timedelta(-400)",
                     *(f"types.SimpleNamespace(total_seconds=lambda: {seconds})" for seconds in ["5.7e4", "'a'", "2**40", "-10**6", "np.nan"])]),
]  # fmt: skip


def imitation(rng):
    """An object with the attributes of a date, a time or a duration."""
    fields = rng.choice([CIVIL, CIVIL, SPAN])
    attributes = {name: rng.choice(values) for name, values in fields.items()}
    if fields is CIVIL and rng.random() < 0.5:
        attributes["tzinfo"] = rng.choice(ZONES)
    if rng.random() < 0.3:
        attributes[rng.choice(list(fields))] = rng.choice(WRONG_NUMBERS)
    if rng.random() < 0.2:
        del attributes[rng.choice(list(fields))]
    return f"types.SimpleNamespace({', '.join(f'{name}={value}' for name, value in attributes.items())})"


def convertible(rng):
    """An object that may become a date, a time or a duration."""
    return rng.choice(OBJECTS) if rng.random() < 0.9 else imitation(rng)


def value(rng):
    """Such an object, or an array."""
    return convertible(rng) if rng.random() < 0.8 else rng.choice(ARRAYS)
ARRAYS = [
    "np.array('2020', 'M8[D]')", "np.array(5, 'm8[h]')", "np.array(5)", "np.array('2020-01')", "np.array([1, 2])", "[]", "()",
    "np.array('2020', '>M8[ms]')", "np.array(['2020'], 'M8')",
]  # fmt: skip


def unit(rng, wrong=0.03):
    """The name of a unit, maybe a multiple of one."""
    chosen = rng.random()
    if chosen < wrong:
        return rng.choice(
            ["", "x", "0s", "-1s", "S", "sec", "s ", " s", "+5s", "5 s", "2147483647D", "2147483648D", "1e3s",
             "[s]", "[25us]", "\u03bcs", "\u00b5s", "generic", "5generic", "s/2", "D/6", "D/7", "Y/12", "ns/10", "as/2", "Ys", "s\0"]
        )  # fmt: skip
    if chosen < 0.7:
        return rng.choice(UNITS)
    if chosen < 0.75:
        return "generic"
    return f"{rng.choice([1, 2, 3, 5, 7, 10, 12, 24, 25, 60, 100, 365, 1000, 86400, 10**9])}{rng.choice(UNITS)}"


def meta(rng):
    """An argument that says which unit to use: a string, bytes, or a tuple."""
    chosen = rng.random()
    if chosen < 0.8:
        return repr(unit(rng))
    if chosen < 0.85:
        return repr(unit(rng, 0).encode())
    name, number = rng.choice(UNITS), rng.choice([1, 2, 25, 0, -1, 2**31, 2**32 + 1, 10**20, 1.5, None])
    more = rng.choice(["", "", "", ", 5", ", 2, None", ", 7, 1", ", 0, None", ", 1, 1, 1"])
    return f"({name!r}, {number}{more})"


def dtype(rng, kinds="Mm"):
    """The name of a dtype with a unit, or without (rarely)."""
    name = unit(rng, 0.01)
    unknown = name == "generic" or rng.random() < 0.05
    return rng.choice(["", "", "", "", ">"]) + rng.choice(kinds) + "8" + ("" if unknown else f"[{name}]")


def date(rng):
    """A date and maybe a time as a string: often right, in every precision, sometimes damaged."""
    chosen = rng.random()
    if chosen < 0.06:
        return rng.choice(["NaT", "nat", "NAT", "", "NaTT", "today", "naT ", " NaT"])
    year = rng.choice(["1970", "1969", "2000", "2024", "1900", "2100", "0001", "9999", "0000", "2023"])
    if rng.random() < 0.15:
        year = rng.choice(["-0001", "-0044", "10000", "+2000", "-5", "292277026596", "-9999999", "12", "99999999999999999999", "292278994", "1677", "2262", "1884"])
    parts = [
        year,
        f"-{rng.choice([1, 1, 2, 2, 3, 6, 11, 12]):02}",
        f"-{rng.choice([1, 1, 2, 28, 29, 30, 31]):02}" if rng.random() < 0.2 else f"-{rng.randint(1, 28):02}",
        f"{rng.choice('TTT ')}{rng.choice([0, 0, 1, 12, 23]):02}",
        f":{rng.choice([0, 0, 5, 30, 59]):02}",
        f":{rng.choice([0, 0, 7, 59]):02}",
        f".{''.join(rng.choice('0019') for _ in range(rng.choice([1, 2, 3, 4, 6, 7, 9, 12, 13, 15, 18, 19, 25, 0])))}",
    ]
    text = "".join(parts[: rng.choice([1, 2, 3, 3, 3, 4, 5, 6, 6, 7, 7])])
    if "T" in text and rng.random() < 0.1:
        text += rng.choice(["Z", "+01", "-0530", "+01:45", "+24:00", "-23:59", "z", "+1", "Z ", " +00", "+0060"])
    if rng.random() < 0.08:
        i = rng.randrange(len(text))
        text = rng.choice([text[:i], text[:i] + text[i + 1 :], text[:i] + rng.choice("-: T9x./\0") + text[i:], " " + text, text + " "])
    return text


def integer(rng, limits=0.3):
    """The number of units in a date or a duration. Often small, sometimes at the limits."""
    if rng.random() >= limits:
        return rng.randint(-40, 40)
    return rng.choice([100, 365, 1461, 10**4, 86400, 10**6, 719162, -719163, 10**9, 10**12, 2**31, 10**15, 10**17, 10**18, 2**62,
                       -(2**62), 2**63 - 1, -(2**63), 1 - 2**63, -(10**18), 9223372036854775])  # fmt: skip


def scalar(rng, kinds="Mm"):
    """A scalar, made from a string or a number."""
    chosen = rng.random()
    if rng.choice(kinds) == "M":
        if chosen < 0.5:
            return f"np.datetime64({date(rng)!r})"
        if chosen < 0.75:
            return f"np.datetime64({date(rng)!r}, {unit(rng)!r})"
        return f"np.datetime64({integer(rng)}, {unit(rng)!r})"
    if chosen < 0.05:
        return "np.timedelta64('NaT')"
    if chosen < 0.1:
        return f"np.timedelta64({integer(rng)})"
    return f"np.timedelta64({integer(rng)}, {unit(rng)!r})"


def array(rng, kinds, shape, layout=0.35):
    """An array of dates or durations, from strings, numbers or scalars."""
    code = dtype(rng, kinds)
    if 0 in shape:
        text = f"np.zeros({shape}, dtype={code!r})"
    elif rng.random() < 0.4 and "M" in code:
        name = code.lstrip(">")[3:-1] or "D"
        # Too precise strings are an error, so use what fits to the unit more often.
        length = {"Y": 4, "M": 7, "W": 10, "D": 10, "h": 13, "m": 16, "s": 19}.get(name, 30)
        data = v.nested(rng, shape, lambda: repr(date(rng)[: length if rng.random() < 0.99 else 30]))
        text = f"np.array({data}, dtype={code!r})"
    else:
        limits = rng.choice([0, 0, 0.5])
        data = v.nested(rng, shape, lambda: str(integer(rng, limits)))
        text = f"np.array({data}, dtype='i8').astype({code!r})"
    return v.laid_out(rng, text, shape, layout)


def operand(rng, kinds, shape):
    """An operand of one of the kinds: a date (M), a duration (m) or a number (n)."""
    kind = rng.choice(kinds)
    if kind == "n":
        if rng.random() < 0.5:
            return v.number(rng)
        return v.array(rng, rng.choice(v.INTEGERS + v.FLOATS + v.NUMBERS), v.broadcastable(rng, shape), 0.2)
    if rng.random() < 0.25:
        return scalar(rng, kind)
    if rng.random() < 0.05:
        return rng.choice([value(rng), repr(date(rng))])
    return array(rng, kind, v.broadcastable(rng, shape))


# Cases -----------------------------------------------------------------------


def construction(rng):
    chosen = rng.random()
    if chosen < 0.35:
        name = rng.choice(["datetime64", "datetime64", "timedelta64"])
        argument = repr(date(rng)) if name == "datetime64" and rng.random() < 0.7 else value(rng)
        return f"np.{name}({argument}{rng.choice(['', '', f', {meta(rng)}', f', {meta(rng)}'])})"
    if chosen < 0.5:
        return f"np.{rng.choice(['datetime64', 'timedelta64'])}({integer(rng)}, {meta(rng)})"
    if chosen < 0.8:
        # The unit is found from the elements.
        elements = [rng.choice([repr(date(rng)), convertible(rng), scalar(rng)]) for _ in range(rng.randint(1, 3))]
        if rng.random() < 0.5:
            elements = [repr(date(rng)) for _ in elements]
        wanted = v.mostly(rng, ["'M8'", f"'M8[{rng.choice(UNITS)}]'", "'datetime64'"], ["'m8'", repr(dtype(rng)), "None"], 0.3)
        function = rng.choice(["array", "array", "asarray", "np.array"]).split(".")[-1]
        return f"np.{function}([{', '.join(elements)}], dtype={wanted})"
    if chosen < 0.9:
        name = rng.choice(["M8", "m8", "datetime64", "timedelta64", ">M8", "<m8", "M", "m", "=M8", "|m8"])
        return f"np.dtype({name + '[' + unit(rng, 0.4) + ']'!r})"
    if chosen < 0.95:
        return f"np.dtype(({rng.choice(['np.datetime64', chr(39) + 'm8' + chr(39)])}, {meta(rng)}))"
    return f"a = {array(rng, 'Mm', v.shape(rng, 1, 3))}\na[...] = {value(rng)}"


def units(rng):
    """Questions about dtypes: promotion, casting, their data."""
    a, b = dtype(rng), dtype(rng)
    if rng.random() < 0.15:
        b = rng.choice(["i8", "f8", "O", "S5", "U", "?", "u8", "V8", "c16", "i1", "T"])
    pairs = [
        f"np.promote_types({a!r}, {b!r})",
        f"np.result_type({a!r}, {b!r})",
        f"np.can_cast({a!r}, {b!r}, {rng.choice(CASTING)})",
        f"np.dtype({a!r}) == np.dtype({b!r})",
        f"np.datetime_data({a!r})",
        f"np.datetime_data(np.dtype({b!r}))",
        f"d = np.dtype({a!r})\nd.str, d.name, d.char, repr(d), str(d), hash(d) == hash(np.dtype({b!r})), d.metadata",
    ]
    return rng.choice(pairs)


# The kinds of operands that operators and ufuncs take.
PAIRS = {
    "+": ["Mm", "mM", "mm"], "-": ["MM", "Mm", "mm"], "*": ["mn", "nm"], "/": ["mm", "mn"], "//": ["mm", "mn"], "%": ["mm"],
    **{operator: ["MM", "mm"] for operator in ("==", "!=", "<", "<=", ">", ">=")},
    "add": ["Mm", "mM", "mm"], "subtract": ["MM", "Mm", "mm"], "multiply": ["mn", "nm"], "divide": ["mm", "mn"],
    "floor_divide": ["mm", "mn"], "remainder": ["mm"], "divmod": ["mm"],
    **{name: ["MM", "mm"] for name in "maximum minimum fmax fmin equal not_equal less less_equal greater greater_equal".split()},
}  # fmt: skip
OPERATORS = [name for name in PAIRS if not name.isidentifier()]
BINARY = [name for name in PAIRS if name.isidentifier()]
UNARY = {"m": "negative positive absolute sign isnat isfinite isinf isnan".split(), "M": "isnat isfinite isinf isnan".split()}
# These have no loops for dates and durations.
UNSUPPORTED = {
    "operator": ["**", "&", "<<", "@"],
    "binary": "power copysign gcd arctan2 logical_and logaddexp hypot fmod".split(),
    "unary": "sqrt invert rint logical_not conjugate floor square reciprocal".split(),
}


def pair(rng, name, shape):
    """Two operands, which the operator or ufunc usually takes."""
    kinds = rng.choice(PAIRS.get(name, ["mm", "Mm"]))
    if rng.random() < 0.15:
        kinds = [rng.choice("Mmn"), rng.choice("Mm")]
    return [operand(rng, kind, shape) for kind in kinds]


def ufunc_options(rng, shape, signatures):
    return v.ufunc_options(
        rng,
        shape,
        dtypes=["'M8'", "'m8'", "np.timedelta64", "'?'", "'f8'", "'O'", repr(dtype(rng))],
        outputs=[f"np.zeros({shape}, {rng.choice([dtype(rng), dtype(rng), 'i8', 'f8', '?', 'O'])!r})"],
        out=0.1,
        signatures=signatures,
    )


def arithmetic(rng):
    shape = v.shape(rng, largest=3)
    chosen = rng.random()
    if chosen < 0.45:
        operator = v.mostly(rng, OPERATORS, UNSUPPORTED["operator"], 0.03)
        a, b = pair(rng, operator, shape)
        return f"{a} {operator} {b}"
    if chosen < 0.75:
        name = v.mostly(rng, BINARY, UNSUPPORTED["binary"], 0.05)
        a, b = pair(rng, name, shape)
        options, before = ufunc_options(rng, shape, ["'MM->m'", "'mm->m'", "'Mm->M'", "'mm->?'", "'mq->m'", "('M8', None, None)", "(None, None, 'm8')"])
        return f"{before}np.{name}({a}, {b}{options})"
    if chosen < 0.85:
        kind = rng.choice("Mm")
        name = v.mostly(rng, UNARY[kind], UNARY["m"] + UNSUPPORTED["unary"], 0.15)
        options, before = ufunc_options(rng, shape, ["'m->m'", "'M->?'", "'m->?'", "('m8', None)"]) if rng.random() < 0.3 else ("", "")
        return f"{before}np.{name}({operand(rng, kind, shape)}{options})"
    name = v.mostly(rng, ["add", "add", "maximum", "minimum", "fmax"], ["subtract", "multiply", "equal"])
    kind = "m" if name == "add" and rng.random() < 0.9 else rng.choice("Mm")
    axis = v.axis(rng, len(shape), several=0.1)
    options = v.keywords(rng, dtype=(0.1, f"'{kind}8'"), initial=(0.2, rng.choice([scalar(rng, kind), scalar(rng), "0", "'NaT'"])))
    if rng.random() < 0.7:
        return f"np.{name}.reduce({array(rng, kind, shape)}, axis={axis}{options})"
    return f"np.{name}.accumulate({array(rng, kind, shape)}, axis={0 if axis == 'None' else axis})"


# Functions for one array: with an axis, for durations only, and some that do not work.
WITH_AXIS = "max min ptp argmax argmin sort argsort nanmax nanmin".split()
DURATIONS = "sum mean cumsum median average nansum nanmean trace diff any all".split()
WITHOUT_AXIS = "unique nonzero count_nonzero ediff1d diff gradient flip nan_to_num trapezoid".split()
UNSUITABLE = "std var prod cumprod round nanmedian nanstd".split()
# Functions for two arrays: for durations and numbers, and for any two that belong together.
PRODUCTS = "dot matmul inner vdot outer kron cross convolve correlate tensordot vecdot".split()
TOGETHER = "union1d intersect1d setdiff1d setxor1d isin append digitize array_equal array_equiv isclose allclose".split()


def functions(rng):
    """Functions that are not specific to dates but treat them in a way of their own."""
    shape = v.shape(rng, rng.choice([0, 1, 1, 1, 2]), 5)
    chosen = rng.random()
    if chosen < 0.05:
        a, b = array(rng, "m", shape), v.array(rng, rng.choice(["i8", "i2", "f8", "?"]), shape, 0.2)
        return f"np.{rng.choice(PRODUCTS)}({a}, {b if rng.random() < 0.9 else a})"
    if chosen < 0.1:
        kind = rng.choice("Mm")
        return f"np.clip({array(rng, kind, shape)}, {scalar(rng, kind)}, {rng.choice(['None', scalar(rng, kind)])})"
    if chosen < 0.13:
        return f"np.average({array(rng, 'Mmm', shape)}, weights=np.arange({shape[-1] if shape else 1}))"
    if chosen < 0.4:
        kinds = v.mostly(rng, ["M", "m"], ["Mm"], 0.2)
        a, b = array(rng, kinds, shape), array(rng, kinds, shape)
        others = [
            f"np.searchsorted(np.sort({a}.ravel()), {operand(rng, kinds, shape)}, side={rng.choice(['left', 'right'])!r})",
            f"np.concatenate([{a}, {b}])",
            f"np.where({v.array(rng, '?', shape, 0)}, {a}, {operand(rng, kinds, shape)})",
            f"np.{rng.choice(TOGETHER)}({a}, {b})",
            f"np.isclose({a}, {b}, atol={rng.choice(['0', scalar(rng, 'm')])}, equal_nan={rng.choice(['True', 'False'])})",
            f"np.interp({a}, {b}, {array(rng, 'Mm', shape)})",
            f"np.{rng.choice(['subtract', 'add', 'less', 'maximum'])}.outer({a}, {b})",
            f"np.{rng.choice(['add', 'maximum', 'subtract'])}.reduceat({a}, [0, {rng.randint(0, 2)}])",
            f"a = {a}\nnp.{rng.choice(['add', 'maximum', 'subtract'])}.at(a, {rng.choice(['0', '[0, 0, -1]', '...'])}, {operand(rng, kinds, ())})",
            f"np.einsum('i,i->', {a}, {b})",
            f"np.cumulative_sum({a}, include_initial=True)",
            f"np.{rng.choice(['cumulative_prod', 'matrix_transpose', 'fft.fft', 'linalg.norm', 'corrcoef', 'cov', 'bincount', 'packbits', 'vander', 'poly'])}({a})",
            f"np.apply_along_axis(np.max, 0, {a})",
            f"np.{rng.choice(['pad', 'roll', 'repeat', 'tile'])}({a}, 1)",
            f"np.select([{v.array(rng, '?', shape, 0)}], [{a}], {rng.choice([scalar(rng, kinds), '0'])})",
            f"np.full({shape}, {scalar(rng)})",
            f"np.full({shape}, {rng.choice(OBJECTS)}, {dtype(rng)!r})",
            f"np.linspace({scalar(rng)}, {scalar(rng)}, 4)",
            f"np.histogram({a}, bins={rng.choice(['3', b])})",
            f"np.quantile({a}, 0.5, method={rng.choice(['linear', 'lower', 'nearest', 'midpoint'])!r})",
            f"np.lexsort(({a}, {b}))",
            f"np.partition({a}, 0)",
            # NumPy crashes if it cannot cast the value.
            f"a = np.zeros((3, {rng.randint(1, 3)}), 'm8[ms]')\nnp.fill_diagonal(a, np.timedelta64({integer(rng, 0)}, {rng.choice(UNITS[3:])!r}))",
            f"np.zeros_like({a})",
            f"np.ones_like({a})",
        ]
        return rng.choice(others)
    name = v.mostly(rng, WITH_AXIS + DURATIONS + WITHOUT_AXIS, UNSUITABLE, 0.05)
    a = array(rng, "m" if name in DURATIONS and rng.random() < 0.9 else "Mm", shape)
    options = v.keywords(
        rng,
        axis=(0.4, v.axis(rng, len(shape), several=0)) if name in WITH_AXIS + DURATIONS else (0, ""),
    )
    if name in ("sort", "argsort"):
        options += v.sorting(rng)
    return f"np.{name}({a}{options})"


def casts(rng):
    """astype and other conversions, from and to all other dtypes."""
    shape = v.shape(rng, rng.choice([0, 1, 1, 2]), 4)
    casting = rng.choice(["", "", f", casting={rng.choice(CASTING)}"])
    casting += v.keywords(rng, copy=(0.05, "False"), order=(0.05, rng.choice(["'F'", "'A'"])), subok=(0.02, "False"))
    others = [*v.NUMBERS, "O", "S", "U", "S3", "S30", "U4", "U40", "V8", "V3", "T", ">i8", ">f4", ">U25", "i4,f8"]
    chosen = rng.random()
    if chosen < 0.3:
        a = array(rng, "Mm", shape) if rng.random() < 0.7 else scalar(rng)
        return f"{a}.astype({dtype(rng)!r}{casting})"
    if chosen < 0.55:
        return f"{array(rng, 'Mm', shape)}.astype({rng.choice(others)!r}{casting})"
    if chosen < 0.85:
        code = rng.choice([*v.NUMBERS, "S", "U", "O", "T", "S10", "U10", ">U20", "U25"])
        if code[-1] == "O":
            data = f"np.array({v.nested(rng, shape, lambda: rng.choice(OBJECTS))}, dtype=object)"
        elif code[0] in "SUT>":
            dates = v.nested(rng, shape, lambda: repr(date(rng) if rng.random() < 0.7 else str(integer(rng))))
            data = f"np.array({dates}, dtype={code!r})"
        else:
            data = v.array(rng, code, shape, 0.3)
        if 0 in shape:
            data = f"np.zeros({shape}, {code!r})"
        return f"{data}.astype({dtype(rng)!r}{casting})"
    if chosen < 0.92:
        return f"np.array({array(rng, 'Mm', shape)}, dtype={dtype(rng)!r})"
    return f"{array(rng, 'Mm', shape)}.view({rng.choice(['i8', 'M8[s]', 'm8', 'u8', 'M8', 'V8', 'S8'])!r})"


def arange(rng):
    """Ranges with few elements: the ends are close to each other."""
    base = rng.choice(UNITS)
    n, step = v.mostly(rng, [0, 1, 5, 9], [-3]), v.mostly(rng, [1, 1, 2, 3, -1, -2, 7], [0])
    first = rng.randint(-30, 30)
    # Not a much smaller or larger one, because that makes long ranges.
    place = UNITS.index(base)
    near = v.mostly(rng, [base], [*UNITS[max(place - 1, 0) : place + 2], f"5{base}"], 0.3)
    if rng.random() < 0.6:
        start = f"np.datetime64({first}, {base!r})"
        stop = rng.choice([f"np.datetime64({first + n * step}, {base!r})", f"np.timedelta64({n * step}, {near!r})", str(n * step)])
        if rng.random() < 0.1:
            start, stop = f"np.datetime64({integer(rng, 1)}, {base!r})", str(n * step)
        code = "M8"
    else:
        start = f"np.timedelta64({first}, {base!r})"
        stop = f"np.timedelta64({first + n * step}, {near!r})"
        code = "m8"
    steps = v.mostly(
        rng,
        ["", f", np.timedelta64({step}, {near!r})", f", {step}"],
        [f", {step}.0", ", None", ", np.timedelta64('NaT')", f", {start}", ", datetime.timedelta(1)", ", 'a'"],
    )
    options = v.keywords(rng, dtype=(0.3, repr(v.mostly(rng, [code, f"{code}[{base}]", f">{code}"], ["M8", "m8", dtype(rng), "i8", "O"], 0.2))))
    chosen = rng.random()
    if chosen < 0.1:
        return f"np.arange('2020-01-30', {rng.choice([repr('2020-02-03'), repr('2020-02'), '5', 'datetime.date(2020, 2, 2)'])}, dtype={rng.choice(['M8', 'M8[D]', 'M8[h]', 'M8[M]'])!r})"
    if chosen < 0.13:
        start, stop = rng.choice([(start, "'2020'"), (stop, "None"), ("None", stop), (f"{first}", stop), (stop, "[1]")])
    if chosen < 0.2:
        return f"np.arange({stop}{options})"
    return f"np.arange({start}, {stop}{steps}{options})"


def subclassed(rng, code):
    """Sometimes the same array as an instance of a subclass, which the result can inherit."""
    return rng.choice([f"np.ma.array({code})", f"np.asarray({code}).view(Subclass)"]) if rng.random() < 0.1 else code


def printing(rng):
    shape = v.shape(rng, rng.choice([0, 1, 1, 2]), 4)
    a = array(rng, "Mm", shape)
    s = scalar(rng)
    chosen = rng.random()
    if chosen < 0.45:
        a = v.mostly(rng, [subclassed(rng, array(rng, "M", shape)), scalar(rng, "M")], [a, rng.choice(OBJECTS)], 0.05)
        zones = [
            "'naive'", "'UTC'", "'local'", "datetime.timezone.utc", "datetime.timezone(datetime.timedelta(hours=5, minutes=30))",
            "datetime.timezone(datetime.timedelta(hours=-11, seconds=-7))", "zoneinfo.ZoneInfo('Europe/London')",
        ]  # fmt: skip
        result = v.mostly(rng, ["date.replace(minute=17)", "date + datetime.timedelta(days=date.day)"], ["None", "5", "1 / 0", "date.date()"], 0.3)
        unusual_zone = f"type('Zone', (datetime.tzinfo,), {{'fromutc': lambda self, date: {result}}})()"
        options = v.keywords(
            rng,
            unit=(0.6, v.mostly(rng, ["'auto'", "'auto'", "None", repr(rng.choice(UNITS))], [repr(unit(rng)), "b's'", "3"])),
            timezone=(0.4, v.mostly(rng, zones, ["'utc'", "None", "b'UTC'", "1", unusual_zone, unusual_zone], 0.2)),
            casting=(0.4, v.mostly(rng, CASTING, ["'x'", "None"], 0.05)),
        )
        return f"np.datetime_as_string({a}{options})"
    if chosen < 0.65:
        return f"x = {s}\n{rng.choice(['repr(x), str(x)', 'x.item()', 'x.tolist()', 'np.isnat(x) or hash(x)', 'bool(x)', 'int(x)', 'float(x)', 'format(x)', 'x.dtype', 'x.data', 'x.__reduce__()'])}"
    if chosen < 0.72:
        spec = v.mostly(rng, ["", "s", ">30", "10"], ["%Y", "d"])
        return f"format({s}, {spec!r})"
    if chosen < 0.9:
        return f"a = {a}\n{rng.choice(['repr(a), str(a)', 'a.tolist()', 'a.item(0)', 'np.array2string(a)', 'np.array_repr(a)', 'np.array_str(a, 30)', 'list(a.flat)', 'a.tobytes()', 'pickle.loads(pickle.dumps(a))', 'copy.deepcopy(a)'])}"
    formatter = rng.choice(["{'datetime': str}", "{'timedelta': repr}", "{'all': lambda x: 'x'}", "{'int': hex}"])
    options = v.keywords(
        rng,
        formatter=(0.5, formatter),
        separator=(0.3, rng.choice(["', '", "''"])),
        threshold=(0.3, rng.choice(["0", "3"])),
        edgeitems=(0.3, rng.choice(["1", "2"])),
        max_line_width=(0.2, "30"),
        prefix=(0.1, "'prefix'"),
        suffix=(0.1, "'suffix'"),
        legacy=(0.2, rng.choice(["'1.13'", "'1.21'", "'1.25'", "'2.1'"])),
    )
    return f"np.array2string({a}{options})"


def local_time(rng):
    """What depends on the time zone of the computer."""
    zone = rng.choice(["EST5EDT,M3.2.0,M11.1.0", "CET-1CEST,M3.5.0,M10.5.0/3", "NPT-5:45", "X+12:34:56", "Europe/London", "UTC0", "X-24", ""])
    a = v.mostly(rng, [array(rng, "M", v.shape(rng, rng.choice([0, 1]), 4)), scalar(rng, "M")], ["['2020', 'NaT']", "np.timedelta64(1)"])
    options = v.keywords(
        rng, unit=(0.5, v.mostly(rng, ["'auto'", repr(rng.choice(UNITS))], ["None"])), casting=(0.3, rng.choice(CASTING))
    )
    result = f"attempt(np.datetime_as_string, {a}, timezone='local'{options})"
    if rng.random() < 0.15:
        # Not the time, which passes.
        result = f"attempt(np.datetime64, {rng.choice(['today', 'now', 'Today'])!r}, {rng.choice(['D', 'h', 'M', 'W', '5D', 'Y'])!r})"
    return (
        f"os.environ['TZ'] = {zone!r}\ntime.tzset()\nresult = {result}\n"
        "del os.environ['TZ']\ntime.tzset()\nresult"
    )


ROLLS = """
    'raise' 'nat' 'forward' 'following' 'backward' 'preceding' 'modifiedfollowing' 'modifiedpreceding'
""".split()
WRONG_ROLLS = ["None", "'x'", "''", "b'nat'", "'FORWARD'", "0"]
WEEKMASKS = [
    "'1111100'", "'1111100'", "'1010101'", "'0000001'", "'Mon'", "'MonTueWed'", "'Mon Tue Wed Thu Fri'", "'  Sun  Sat '",
    "'Mon\\tTue'", "'Mon Mon'", "[1, 1, 1, 1, 1, 0, 0]", "[0, 0, 0, 1, 0, 0, 0]", "[True] * 7",
    "np.array([1, 1, 0, 0, 0, 0, 1], 'i2')", "[2] * 7",
]  # fmt: skip
WRONG_WEEKMASKS = [
    "'0000000'", "'111110'", "'11111000'", "'1111102'", "'1111100 '", "'Sat,Sun'", "'mon'", "''", "'Monday'", "'Mon Tue X'",
    "[1] * 6", "[1.0] * 7", "['1'] * 7", "np.ones((7, 1))", "None", "5", "b'1111100'",
]  # fmt: skip
HOLIDAYS = [
    "['2020-01-01', '2020-01-02']", "['2020-01-03', '2020-01-03', '2020-01-04', 'NaT']", "[]",
    "np.array(['2020-01-01'], 'M8[D]')", "[datetime.date(2020, 1, 7), datetime.date(1970, 1, 1)]",
    "np.arange('2020-01-06', '2020-01-10', dtype='M8[D]')",
]  # fmt: skip
WRONG_HOLIDAYS = [
    "'2020-01-06'", "None", "np.array(['2020-01-01'], 'M8[s]')", "np.array(['2020-01'], 'M8[M]')", "['2020-01-01T05']",
    "[['2020-01-01']]", "[5]", "['x']",
]  # fmt: skip


def business_days(rng):
    shape = v.shape(rng, rng.choice([0, 0, 1, 1, 2]), 5)
    # NumPy counts one day after the other if the number of days overflows, so the dates stay below that.
    far = rng.random() < 0.1

    def day():
        # 18262 is the first day of 2020.
        if far:
            return str(rng.choice([10**6, -(10**6), 2**31, 10**12, -(10**12), 10**17, -(2**63)]))
        return str(rng.choice([18262 + rng.randint(-9, 40), rng.randint(-20, 20)]))

    def dates():
        """An argument with dates."""
        chosen = rng.random()
        if chosen < 0.2:
            return repr(v.mostly(rng, ["2020-01-01", "2020-01-04", "2020-01-05", "NaT", "1969-12-31", "0001-01-01"], ["2020-01", "2020-01-04T05", "x"]))
        if chosen < 0.25:
            return rng.choice(OBJECTS)
        shaped = v.broadcastable(rng, shape)
        if chosen < 0.35:
            days = v.nested(rng, shaped, lambda: rng.choice(["'NaT'", "'2020-02-29'", "'2020-01-01'", "'2019-12-31'"]))
            return days if rng.random() < 0.5 else f"np.array({days}, 'M8[D]')"
        days = v.nested(rng, shaped, day)
        code = v.mostly(rng, ["M8[D]", "M8[D]", ">M8[D]", "M8[M]", "M8[W]"], ["M8[s]", "M8[Y]", "M8", "m8[D]", "i8", "O"], 0.05)
        return subclassed(rng, v.laid_out(rng, f"np.array({days}, 'i8').astype({code!r})", shaped, 0.2))

    mask, holidays = v.mostly(rng, WEEKMASKS, WRONG_WEEKMASKS), v.mostly(rng, HOLIDAYS, WRONG_HOLIDAYS)
    calendar = f"np.busdaycalendar({rng.choice(['', mask, f'{mask}, {holidays}', f'holidays={holidays}'])})"
    if rng.random() < 0.15:
        return f"c = {calendar}\nc.weekmask, c.holidays"
    name = rng.choice(["busday_offset", "busday_offset", "busday_count", "busday_count", "is_busday"])
    output = {"busday_offset": "M8[D]", "busday_count": "i8", "is_busday": "?"}[name]
    output = v.mostly(rng, [output], ["M8[D]", "M8[s]", "i8", "?", "i4", "O"], 0.3)
    options = v.keywords(rng, weekmask=(0.4, mask), holidays=(0.4, holidays), out=(0.08, f"np.zeros({shape}, {output!r})"))
    if rng.random() < 0.25:
        options = f", busdaycal={v.mostly(rng, [calendar], ['None', '1'], 0.05)}"
    elif rng.random() < 0.02:
        options += f", busdaycal={calendar}"
    if name == "is_busday":
        return f"np.is_busday({dates()}{options})"
    if name == "busday_count":
        return f"np.busday_count({dates()}, {dates()}{options})"
    several = v.nested(rng, v.broadcastable(rng, shape), lambda: str(rng.randint(-12, 12)))
    offsets = v.mostly(
        rng,
        [str(rng.randint(-12, 12)), several, f"np.array({several}, {rng.choice(['i8', 'i4', '>i2'])!r})"],
        [v.array(rng, rng.choice(["u1", "f8", "?", "m8[D]", "O"]), shape, 0.2), str(integer(rng)), "None", "1.5"],
    )
    if rng.random() < 0.9:
        options = f", roll={v.mostly(rng, ROLLS, WRONG_ROLLS, 0.05)}" + options
    return f"np.busday_offset({dates()}, {offsets}{options})"


def case(rng):
    makers = [construction, units, arithmetic, functions, casts, arange, printing, local_time, business_days]
    text = rng.choices(makers, [5, 2, 5, 3, 5, 2, 4, 1, 5])[0](rng)
    imports = [name for name in ("copy", "datetime", "os", "pickle", "time", "types", "zoneinfo") if f"{name}." in text.replace("np.datetime", "")]
    return "".join(f"import {name}\n" for name in imports) + text
