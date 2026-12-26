"""Sorting, searching, sets, sums, statistics, histograms, and functions of signals.

The order of equal keys, that of the other elements of a partition, and the grouping of
additions are part of a result. They depend on the algorithm, and that on the number of
elements, so some arrays have a few hundred of them.
"""

import ast
import math

import values as v

NUMBERS = v.NUMBERS
REAL = v.INTEGERS + v.FLOATS * 3
FLOATING = v.FLOATS + v.COMPLEX
RECORDS = v.STRUCTS + [
    {"names": ["b", "a"], "formats": ["<i2", "f8"], "offsets": [8, 0], "itemsize": 12},
]
SORTABLE = NUMBERS * 2 + v.TIMES + v.STRINGS + ["O", "O", "T", "T", "V4", "R", *RECORDS]
# `lexsort` of NumPy crashes with strings of variable length that are not contiguous.
KEYS = [dtype for dtype in SORTABLE if dtype != "T"]
SUMMABLE = NUMBERS * 3 + ["f4", "f8", "c8", "c16"] * 3
SUMMABLE += ["O", "O", "m8[s]", "m8", "M8[D]", "S3", "T", "R"]
AVERAGED = v.INTEGERS + ["?"] + FLOATING * 4 + ["O", "O", "m8[s]", "M8[D]", "R"]


# Arrays ----------------------------------------------------------------------

def long_shape(rng, ndim=None):
    """A shape with a long axis.

    The lengths are around those of vectors, of blocks in sorting networks and in pairwise sums,
    and of the medians that are found in another way.
    """
    if ndim is None:
        ndim = rng.choice([1, 1, 2, 3])
    shape = [rng.randint(1, 3) for _ in range(ndim)]
    length = rng.choice([17, 65, 129, 300, 1025, rng.randint(10, 700), rng.randint(10, 700)])
    shape[rng.randrange(ndim)] = length
    return tuple(shape)


# Objects that can be together in an array. Most of them can be compared and added.
OBJECTS = [
    ["1", "2", "-3", "0", "10**30"], ["0.5", "2", "np.nan", "-1.5"], ["np.nan", "np.nan", "2"],
    ["'a'", "'b'", "''"], ["True", "1j", "2.5"], ["1", "None", "'a'"],
    ["np.int8(100)", "3", "np.float32(0.1)"],
    ["np.float32(1.5)", "np.float64(np.nan)", "2", "np.float16(1)", "np.complex64(1 - 1j)"],
    ["np.timedelta64(1, 's')", "np.timedelta64('NaT')", "np.timedelta64(-2, 'h')", "3"],
    ["np.True_", "np.uint8(200)", "np.longdouble(0.5)", "np.int64(2**62)", "-0.0"],
]  # fmt: skip
FRACTION, DECIMAL = "__import__('fractions').Fraction", "__import__('decimal').Decimal"
DATE, DURATION = "__import__('datetime').date", "__import__('datetime').timedelta"
# Objects of other classes, which do not know the numbers of the package.
OTHER_OBJECTS = [
    [f"{FRACTION}(1, 3)", f"{FRACTION}(-2)", "3", "2.5"], [f"{FRACTION}(7, 2)", "1", "0"],
    [f"{DECIMAL}('1.5')", f"{DECIMAL}('-0.1')", "3"], [f"{DECIMAL}(2)", f"{DECIMAL}('NaN')"],
    [f"{DURATION}(1)", f"{DURATION}(-2, 5)", f"{DURATION}(0)"],
    [f"{DATE}(2000, 1, 1)", f"{DATE}(1999, 1, 1)"], ["{1}", "{1, 2}", "{2}", "set()"],
    ["Index(1)", "Index(2)"], ["np.array(1)", "np.array(2.5)"],
]  # fmt: skip


def objects(rng, shape, layout=0.6):
    """An array of Python objects."""
    choices = rng.choice(OBJECTS if rng.random() < 0.75 else OTHER_OBJECTS)
    data = v.nested(rng, shape, lambda: rng.choice(choices))
    text = f"np.zeros({shape}, dtype=object)" if 0 in shape else f"np.array({data}, dtype=object)"
    return v.laid_out(rng, text, shape, layout)


def records(rng, dtype, shape, layout=0.6):
    """An array with fields. They have few different values, so that some records are equal."""

    def value(dtype, shape=()):
        if isinstance(dtype, list):
            return f"({', '.join(value(*field[1:]) for field in dtype)},)"
        if dtype in ("i2", "<i2", "i4", "u1") and rng.random() < 0.7:
            return v.nested(rng, shape, lambda: str(rng.randint(0, 2)))
        return v.nested(rng, shape, lambda: v.element(rng, dtype))

    if isinstance(dtype, str):
        fields = [("", field) for field in dtype.split(",")]
    elif isinstance(dtype, dict):
        fields = [("", field) for field in dtype["formats"]]
    else:
        fields = dtype
    text = f"np.array({v.nested(rng, shape, lambda: value(fields))}, dtype={dtype!r})"
    if 0 in shape:
        text = f"np.zeros({shape}, dtype={dtype!r})"
    return v.laid_out(rng, text, shape, layout)


def rationals(rng, shape, layout=0.6):
    """An array of the dtype that NumPy's tests define."""
    numbers = v.nested(rng, shape, lambda: f"rational({rng.randint(-3, 5)}, {rng.randint(1, 3)})")
    text = f"np.zeros({shape}, dtype=rational)"
    if 0 not in shape:
        text = f"np.array({numbers}, dtype=rational)"
    return v.laid_out(rng, text, shape, layout)


def long_array(rng, dtype, shape, layout=0.4):
    """An array with more elements than one wants to write down, some of them equal.

    Either a few random elements come again and again, or it is a sequence that jumps.
    """
    kind = dtype.lstrip("<>")[0] if plain(dtype) else "V"
    if rng.random() < 0.07 and kind in "iufcmMSU" and shape[-1] % 4 == 0:
        # An order for which each median of three elements is a bad pivot (Musser 1997).
        half = f"np.arange({shape[-1] // 2})"
        order = f"np.append({half} + {half} % 2 * {shape[-1] // 2 - 1}, {half} * 2 + 1)"
        text = f"np.resize({order} // {rng.choice([1, 1, 2, 5])}, {shape}).astype({dtype!r})"
        return laid_out(rng, dtype, text, shape, layout)
    if rng.random() < 0.5 or kind in "OTSUVR":
        few = array(rng, dtype, (rng.choice([2, 3, 6, 11, 23]),), 0)
        return laid_out(rng, dtype, f"np.resize({few}, {shape})", shape, layout)
    step, count = rng.choice([1, 7, 37, 1009]), rng.choice([2, 5, 11, 53, 499, 10007])
    text = f"np.arange({math.prod(shape)}).reshape({shape}) * {step} % {count}"
    if kind in "fc":
        # Most sums of such numbers are rounded.
        text = f"({text}) * {rng.choice(['0.1', '1.0', '-1e-3', '1 / 3'])}"
    elif kind in "im":
        text = f"{text} - {rng.choice([0, 1, count // 2])}"
    return v.laid_out(rng, f"({text}).astype({dtype!r})", shape, layout)


def plain(dtype):
    """Whether a dtype has no fields."""
    return isinstance(dtype, str) and "," not in dtype


def laid_out(rng, dtype, text, shape, layout):
    """The array somewhere else in memory, unless the elements own memory themselves."""
    text = v.laid_out(rng, text, shape, layout)
    return text.replace("unaligned(", "np.copy(") if dtype == "T" else text


def array(rng, dtype, shape, layout=0.6):
    """An array of any dtype, also ``O`` for objects, ``T`` for StringDType, ``R`` for rationals."""
    if layout and len(shape) > 1 and 0 not in shape and rng.random() < 0.02:
        # The same element is part of several rows.
        *others, count, length = shape
        row = array(rng, dtype, (*others, count + length - 1), 0)
        windows = f"{row}, {length}, -1, writeable={rng.random() < 0.8}"
        return f"np.lib.stride_tricks.sliding_window_view({windows})"
    if math.prod(shape) > 40:
        return long_array(rng, dtype, shape, layout)
    if dtype in ("O", "R"):
        return (objects if dtype == "O" else rationals)(rng, shape, layout)
    if dtype == "T":
        if rng.random() < 0.4:
            # There may be missing values.
            return v.strings(rng, shape, layout)
        data = v.nested(rng, shape, lambda: v.element(rng, "U"))
        text = f"np.zeros({shape}, dtype='T')" if 0 in shape else f"np.array({data}, dtype='T')"
        return laid_out(rng, dtype, text, shape, layout)
    make = v.array if plain(dtype) else records
    return make(rng, dtype, shape, layout)


def operand(rng, dtypes=NUMBERS, ndim=None, long=0.15):
    """An array and its shape."""
    dtype = rng.choice(dtypes)
    if plain(dtype) and dtype[0] in "iufcmMU" and rng.random() < 0.08:
        dtype = ">" + dtype
    if ndim is None and rng.random() < 0.05:
        # Older functions have a limit of 32 axes, and arrays one of 64.
        ndim = rng.choice([4, 4, 5, 5, 6, 6, 32, 33, 64])
    if ndim is not None and ndim > 6:
        shape = [1] * ndim
        for _ in range(2):
            shape[rng.randrange(ndim)] = rng.randint(1, 3)
        shape = tuple(shape)
    elif rng.random() < long and ndim != 0:
        shape = long_shape(rng, ndim)
    else:
        shape = v.shape(rng, ndim)
    return array(rng, dtype, shape), shape


# Other things with the same elements as an array, or with some of them.
FORMS = [
    "{}.tolist()", "{}.tolist()", "tuple({})", "np.asmatrix({})", "{}.view(Subclass)",
    "{}.view(np.recarray)", "memoryview({})", "iter({})", "np.ma.array({})",
    "np.ma.masked_equal({}, 1)", "np.ma.masked_invalid({})",
]  # fmt: skip


def array_like(rng, array):
    """The array itself, or rarely something like it."""
    chance = rng.random()
    if chance < 0.08:
        return rng.choice(FORMS).format(array)
    return v.number(rng) if chance < 0.1 else array


def value(rng, dtype):
    """A number, or something else if the elements are something else."""
    kind = dtype.lstrip("<>")[0] if plain(dtype) else "V"
    if kind not in "mMSUTR" or rng.random() < 0.15:
        return v.number(rng)
    return rng.choice({
        "R": ["rational(1, 3)", "rational(-2)", "2"],
        "m": ["np.timedelta64(3, 's')", "np.timedelta64(-1, 'D')", "np.timedelta64('NaT')", "5"],
        "M": ["np.datetime64('2000-02-29')", "np.datetime64('1969-12-31T23', 's')", "'2001'"],
    }.get(kind, ["'b'", "''", "b'a'", "np.str_('zz')"]))  # fmt: skip


# Arguments -------------------------------------------------------------------

# What is not an axis, or in an unusual way.
ODD_AXES = [
    "0.0", "'0'", "True", "np.int16(0)", "np.array(0)", "np.array([0])", "[0]", "(0, 0)", "()",
    "2**40", "-2**70", "np.uint8(0)",
]  # fmt: skip


def axis(rng, ndim, none=0.2, several=0.0):
    """An axis argument, for one axis unless `several` says otherwise."""
    if rng.random() < 0.03:
        return rng.choice(ODD_AXES)
    if ndim == 0 and none > 0:
        return rng.choice(["None"] * 6 + ["0", "-1", "1", "()"])
    return v.axis(rng, ndim, none=none, several=several)


def axes_of(axis, ndim):
    """The numbers of the axes that an argument means. It does not matter for wrong ones."""
    try:
        axes = ast.literal_eval(axis)
    except ValueError:
        axes = 0
    if axes is None:
        return set(range(ndim))
    axes = axes if isinstance(axes, tuple) else (axes,)
    return {a % ndim for a in axes if isinstance(a, int)} if ndim else set()


def reduced(shape, axis, keepdims=False):
    """The shape without the axes of an argument."""
    axes = axes_of(axis, len(shape))
    if keepdims:
        return tuple(1 if i in axes else n for i, n in enumerate(shape))
    return tuple(n for i, n in enumerate(shape) if i not in axes)


def along(shape, axis):
    """The lengths of the axes of an argument."""
    axes = axes_of(axis, len(shape))
    return tuple(n for i, n in enumerate(shape) if i in axes)


OUTPUTS = ["f8", "f8", "f8", "f4", "f2", "i8", "c16", "O", ">f8", "M8[s]", "?"]
ODD_OUTPUTS = ["None", "[]", "np.zeros(3)", "(np.zeros(3),)", "np.float64(1)", "..."]


def output(rng, shape, dtypes=OUTPUTS):
    """An array for `out`, mostly one that fits."""
    if rng.random() < 0.05:
        return rng.choice(ODD_OUTPUTS)
    dtype = rng.choice(dtypes)
    return f"np.zeros({shape}, dtype=object)" if dtype == "O" else array(rng, dtype, shape)


def mask(rng, shape):
    """An array for `where`."""
    if rng.random() < 0.1:
        return rng.choice(["True", "False", "None", "[1, 0]", "np.array(False)", "'x'"])
    return v.array(rng, "?", v.broadcastable(rng, shape), 0.2)


def flag(rng):
    """Something that says yes or no."""
    if rng.random() < 0.85:
        return rng.choice(["True", "True", "False"])
    return rng.choice(["None", "1", "0", "np.True_", "'no'", "[]", "2.5"])


SCALARS = [
    "np.float32(0.1)", "np.float64(-2.5)", "np.int8(3)", "np.uint64(2**63)", "np.bool(True)",
    "np.complex128(1 - 2j)", "np.str_('ab')", "np.bytes_(b'')", "np.timedelta64(3, 's')",
    "np.datetime64('NaT')", "np.zeros(1, 'i4,f8')[0]",
]  # fmt: skip

# The functions that are methods as well, and their arguments that can be passed by position.
METHODS = {
    **dict.fromkeys(["sort", "argsort"], "axis kind order"),
    **dict.fromkeys(["partition", "argpartition"], "kth axis kind order"),
    "searchsorted": "v side sorter",
    **dict.fromkeys(["argmax", "argmin"], "axis out"),
    **dict.fromkeys(["sum", "prod"], "axis dtype out keepdims initial where"),
    **dict.fromkeys(["cumsum", "cumprod", "mean"], "axis dtype out"),
    **dict.fromkeys(["all", "any"], "axis out keepdims"),
    **dict.fromkeys(["max", "min"], "axis out keepdims initial where"),
    **dict.fromkeys(["var", "std"], "axis dtype out ddof keepdims"),
    "clip": "min max out",
    "round": "decimals out",
}


def given(rng, **choices):
    """Those of the arguments that are passed: ``name=(probability, text)``."""
    return {name: text for name, (p, text) in choices.items() if rng.random() < p}


def arguments(rng, order, given):
    """Source code of arguments, some of which are passed by position."""
    given = dict(given)
    texts = []
    for name in order.split():
        if name not in given or rng.random() < 0.5:
            break
        texts.append(given.pop(name))
    named = [f"{name}={text}" for name, text in given.items()]
    rng.shuffle(named)
    if rng.random() < 0.01:
        texts.insert(0, "1")
    if rng.random() < 0.015:
        # For a wrong name, Python may suggest a similar one.
        name = rng.choice(["foo", "axis", *given])
        named.append(f"{rng.choice([name + 's', name.title(), name[:-1] or 'foo'])}=1")
    return "".join(f", {text}" for text in texts + named)


def call(rng, name, array, given):
    """A call of a function of the package, or of the method with the same name."""
    text = arguments(rng, METHODS.get(name, ""), given)
    if name in METHODS and rng.random() < 0.4:
        if rng.random() < 0.1:
            classes = [f"np.asmatrix({array})", f"{array}.view(Subclass)"]
            array = rng.choice(SCALARS if rng.random() < 0.5 else classes)
        return f"a = {array}\na.{name}({text.removeprefix(', ')})"
    return f"np.{name}({array_like(rng, array)}{text})"


# Sorting and searching -------------------------------------------------------

KINDS = ["'quicksort'", "'heapsort'", "'mergesort'", "'stable'"] * 4 + [
    "None", "'Q'", "'s'", "'timsort'", "0", "''", "b'stable'",
]  # fmt: skip


def order(rng, array):
    """Names of fields, or something wrong, which is what all names are without fields."""
    names = [name for name in "abxyps" if f"'{name}'" in array.partition("dtype=")[2]]
    names = names or (["f0", "f1"] if "i4,f8" in array else [])
    if not names or rng.random() < 0.1:
        return rng.choice(["None", "'a'", "[]", "['a', 'a']", "'z'", "0", "[None]"])
    if rng.random() < 0.5:
        return repr(rng.choice(names))
    return repr(rng.sample(names, rng.randint(1, len(names))))


def has_fields(array):
    return "[('" in array or "i4,f8" in array or "'names'" in array


def writeable(rng, array):
    """The same array. Few calls should fail only because it must not be changed."""
    return array if rng.random() < 0.1 else array.replace("readonly(", "np.copy(")


def sorting(rng):
    a, shape = operand(rng, SORTABLE, long=0.4)
    by_kind = rng.random() < 0.6
    options = given(
        rng,
        axis=(0.5, axis(rng, len(shape), none=0.1)),
        order=(0.5 if has_fields(a) else 0.02, order(rng, a)),
        kind=(0.6 if by_kind else 0.02, rng.choice(KINDS)),
        stable=(0.02 if by_kind else 0.4, flag(rng)),
        descending=(0.02 if by_kind else 0.6, flag(rng)),
    )
    return call(rng, rng.choice(["sort", "argsort"]), writeable(rng, a), options)


def partitioning(rng):
    a, shape = operand(rng, SORTABLE, long=0.4)
    chosen = axis(rng, len(shape), none=0.1)
    n = math.prod(along(shape, chosen))
    kth = [rng.randint(-n, n - 1) if n else 0 for _ in range(rng.choice([1, 1, 2, 3, 5]))]
    if rng.random() < 0.06:
        kth = rng.choice([
            "1.0", "True", "None", "[]", "[[0]]", "'0'", str(n), str(-n - 1), "2**65", "[0, 0.5]",
            "np.array(0, dtype='O')", "np.uint64(0)", "range(2)",
        ])  # fmt: skip
    elif len(kth) == 1:
        kth = rng.choice([str(kth[0]), str(kth[0]), f"[{kth[0]}]", f"np.int8({kth[0] % 100})"])
    else:
        kth = rng.choice([str(kth), str(tuple(kth)), f"np.array({kth}, dtype='>i2')"])
    options = given(
        rng,
        kth=(1, kth),
        axis=(0.6, chosen),
        kind=(0.05, rng.choice(["'introselect'", "'i'", "'quickselect'", "None"])),
        order=(0.5 if has_fields(a) else 0.02, order(rng, a)),
    )
    return call(rng, rng.choice(["partition", "argpartition"]), writeable(rng, a), options)


SIDES = ["'left'", "'right'", "'right'"] * 8 + ["'l'", "'RIGHT'", "None", "0", "'middle'"]


def searching(rng):
    dtype = rng.choice(SORTABLE)
    a, shape = operand(rng, [dtype], rng.choice([1] * 19 + [0, 2]), long=0.3)
    others = [dtype] if rng.random() < 0.7 else NUMBERS if dtype in NUMBERS else SORTABLE
    keys = array_like(rng, operand(rng, others)[0])
    n = shape[0] if shape else 0
    sorter = rng.choice([
        *["np.argsort(a)", "np.argsort(a).astype('i2')", "np.argsort(a)[::-1]"] * 4,
        "np.argsort(a).tolist()", "np.argsort(a).astype('f8')", "np.argsort(a).astype('u8')",
        f"np.arange({n})[::-1]", f"np.arange({n}) - 1", f"[0] * {n}", "[0]", "None",
        f"np.full({n}, 100)",
    ])  # fmt: skip
    prepared = rng.random() < 0.8
    options = given(
        rng,
        v=(1, keys),
        side=(0.6, rng.choice(SIDES)),
        sorter=(0.1 if prepared else 0.8, sorter),
    )
    lines = f"a = {a}\n" + ("a = np.sort(a, axis=0)\n" if prepared and shape else "")
    return lines + call(rng, "searchsorted", "a", options).removeprefix("a = a\n")


def lexsorting(rng):
    if rng.random() < 0.1:
        numbers, _ = operand(rng, NUMBERS + ["O", "S3"], long=0.3)
        return f"np.sort_complex({array_like(rng, numbers)})"
    first, shape = operand(rng, KEYS, rng.choice([None, 1, 1]), long=0.4)
    keys = first
    if rng.random() < 0.8:
        others = []
        for _ in range(rng.randint(0, 2)):
            other = v.shape(rng, len(shape)) if rng.random() < 0.05 else shape
            others.append(array(rng, rng.choice(NUMBERS), other))
        keys = rng.choice(["({},)", "[{}]"]).format(", ".join([first, *others]))
    return f"np.lexsort({keys}{v.keywords(rng, axis=(0.4, axis(rng, len(shape), none=0.05)))})"


# Sets ------------------------------------------------------------------------


def sets(rng):
    name = rng.choice("""
        unique unique unique unique unique unique unique_all unique_counts unique_inverse
        unique_values isin isin isin intersect1d intersect1d union1d setdiff1d setxor1d
    """.split())  # fmt: skip
    dtypes = SORTABLE if rng.random() < 0.6 else NUMBERS
    if name == "isin" and rng.random() < 0.4:
        # Small integers are looked up in a table.
        dtypes = ["?", "i1", "u1", "i2", "u8", "i8"]
    a, shape = operand(rng, dtypes, long=0.3)
    if name == "unique":
        flags = {f: (0.35, flag(rng)) for f in ("return_index", "return_inverse", "return_counts")}
        flags |= {f: (0.15, flag(rng)) for f in ("equal_nan", "sorted")}
        text = v.keywords(rng, axis=(0.35, axis(rng, len(shape))), **flags)
        return f"np.unique({array_like(rng, a)}{text})"
    if name.startswith("unique"):
        return f"np.{name}({array_like(rng, a)})"
    b, _ = operand(rng, dtypes, rng.choice([None, 1]))
    if rng.random() < 0.3:
        b = f"{a}[:2]" if shape else a
    options = {}
    if name != "union1d":
        options["assume_unique"] = (0.3, flag(rng))
    if name == "intersect1d":
        options["return_indices"] = (0.4, flag(rng))
    if name == "isin":
        options["invert"] = (0.3, flag(rng))
        options["kind"] = (0.4, rng.choice(["'sort'", "'table'"] * 5 + ["None", "'SORT'", "1"]))
    a, b = array_like(rng, a), array_like(rng, b)
    return f"np.{name}({a}, {b}{v.keywords(rng, **options)})"


# Reductions and running totals -----------------------------------------------

# The functions with an axis, and their other arguments.
REDUCTIONS = {
    **dict.fromkeys(["sum", "prod", "nansum", "nanprod"], "dtype out keepdims initial where"),
    **dict.fromkeys("max min amax amin nanmax nanmin".split(), "out keepdims initial where"),
    **dict.fromkeys(["all", "any"], "out keepdims where"),
    **dict.fromkeys("ptp argmax argmin nanargmax nanargmin".split(), "out keepdims"),
    **dict.fromkeys("cumsum cumprod nancumsum nancumprod".split(), "dtype out"),
    **dict.fromkeys(["cumulative_sum", "cumulative_prod"], "dtype out include_initial"),
    "count_nonzero": "keepdims",
}
MOMENTS = "dtype out ddof keepdims where mean correction"
STATISTICS = {
    **dict.fromkeys(["mean", "nanmean"], "dtype out keepdims where"),
    **dict.fromkeys(["var", "std", "nanvar", "nanstd"], MOMENTS),
    **dict.fromkeys(["median", "nanmedian"], "out overwrite_input keepdims"),
}
FREEDOM = ["0", "1", "1", "2", "-1", "0.5", "100", "np.int8(1)", "None", "[1, 0]"]


def reduction(rng, functions=REDUCTIONS, dtypes=SUMMABLE):
    """A call that takes the elements along axes together, with any of its arguments."""
    name = rng.choice(list(functions))
    running = "cum" in name
    if name in ("all", "any", "count_nonzero", "argmax", "argmin"):
        dtypes = SORTABLE
    elif name.endswith(("max", "min", "ptp")):
        dtypes = NUMBERS * 3 + v.TIMES + ["O", "O", "T", "S3", RECORDS[1]]
    dtype = rng.choice(dtypes)
    a, shape = operand(rng, [dtype], long=0.25)
    if name == "nanmedian" and rng.random() < 0.05:
        # Along long axes there is one call for each row.
        shape = rng.choice([(600, 2), (2, 599), (2, 600), (3, 1, 700)])
        a = long_array(rng, dtype, shape)
    chosen = axis(
        rng,
        len(shape),
        none=0.05 if name.startswith("cumulative") else 0.2,
        several=0 if running or "arg" in name else 0.2,
    )
    keepdims = "keepdims" in functions[name] and rng.random() < 0.3
    choices = {
        "dtype": (0.2, v.dtype(rng, ["f8", "f4", "c16", "i8", "O"] * 3 + NUMBERS + ["S3", "m8"])),
        "initial": (0.2, value(rng, dtype) if rng.random() < 0.95 else "None"),
        "where": (0.15, mask(rng, shape)),
        "ddof": (0.3, rng.choice(FREEDOM)),
        "correction": (0.1, rng.choice(["0", "1", "0.5", "None"])),
        "mean": (0.1, v.array(rng, "f8", reduced(shape, chosen, keepdims=True), 0.1)),
        "overwrite_input": (0.4, flag(rng)),
        "include_initial": (0.4, flag(rng)),
    }
    names = [n for n in functions[name].split() if n in choices]
    # These two have no default for arrays with several axes.
    needed = name.startswith("cumulative")
    options = given(rng, axis=(0.95 if needed else 0.75, chosen), **{n: choices[n] for n in names})
    if keepdims:
        options["keepdims"] = flag(rng) if rng.random() < 0.2 else "True"
    lines = ""
    if "out" in functions[name] and rng.random() < 0.15:
        used = options.get("axis", "None")
        size = reduced(shape, used, keepdims)
        if running:
            size = (math.prod(shape),) if used == "None" or not shape else shape
        # NumPy crashes after a reduction with an initial value if the output has references,
        # but the calculation needs none, and if the output of running totals has no dimensions.
        objects = "dtype" not in options and name not in ("all", "any") and functions is REDUCTIONS
        possible = objects or dtype not in ("O", "T")
        if rng.random() < 0.25 and possible and not (running and not shape):
            # The output is a part of the input.
            index = tuple(
                (slice(1) if keepdims else 0) if i in axes_of(used, len(shape)) else slice(None)
                for i in range(len(shape))
            )
            part = ", ".join({0: "0", slice(1): ":1"}.get(i, ":") for i in index) or "..."
            lines, a = f"a = {a}\n", "a"
            options["out"] = rng.choice(["a", "a", "a[::-1]", "a.T"]) if running else f"a[{part}]"
        else:
            outputs = ["i8", "i8", "i4"] if "arg" in name else ["f8", "f8", "c16", "f4", "?", "i8"]
            lines = f"out = {output(rng, size, outputs + ['O'] * objects)}\n"
            options["out"] = "out"
    if "overwrite_input" in options and a != "a":
        lines += f"a = {a}\n"
        a = "a"
    return lines + call(rng, name, a, options)


def statistic(rng):
    return reduction(rng, STATISTICS, AVERAGED)


def many(rng):
    """Totals of more elements than fit into the buffer for casts, and into blocks of sums."""
    count = rng.choice([8191, 8192, 8193, 10000, 16385, 20001])
    shape = rng.choice([(count,), (count,), (3, count), (count, 3), (2, 2, count // 4), (150, 131)])
    dtype = rng.choice(["f2", "f4", "f8", "c8", "c16", ">f4", ">f8", ">c8", "i2", "?", "i8", "u4"])
    name = rng.choice("""
        sum sum mean mean var std nansum nanmean cumsum prod median max argmin sort argsort
        partition argpartition unique_values
    """.split())
    one = name in ("cumsum", "argmin", "sort", "argsort", "partition", "argpartition")
    chosen = v.axis(rng, len(shape), several=0 if one else 0.3)
    a = long_array(rng, dtype, shape, 0.6)
    if name == "unique_values":
        return f"np.unique_values({a})"
    options = given(
        rng,
        kth=("partition" in name, str(rng.randrange(math.prod(along(shape, chosen))))),
        axis=(0.8, chosen),
        dtype=(0.3 * (name in ("sum", "mean", "cumsum", "var")), v.dtype(rng, FLOATING)),
        where=(0.1 * (name in ("sum", "mean", "std")), f"np.arange({shape[-1]}) % 5 != 1"),
    )
    return call(rng, name, writeable(rng, a), options)


def average(rng):
    a, shape = operand(rng, AVERAGED)
    chosen = axis(rng, len(shape), several=0.2)
    weights = shape if rng.random() < 0.5 else along(shape, chosen)
    dtype = rng.choice(["i8", "f8", "f8", "f4", "u1", "?", "c16", "O"])
    text = v.keywords(
        rng,
        axis=(0.8, chosen),
        weights=(0.8, array(rng, dtype, weights)),
        returned=(0.4, flag(rng)),
        keepdims=(0.2, flag(rng)),
    )
    return f"np.average({array_like(rng, a)}{text})"


ESTIMATES = """
    inverted_cdf averaged_inverted_cdf closest_observation interpolated_inverted_cdf hazen weibull
    linear median_unbiased normal_unbiased lower higher midpoint nearest
""".split()
ODD_LEVELS = [
    "-0.1", "1.5", "101", "np.nan", "None", "'0.5'", "True", "np.float32(0.3)", "np.float16(0.7)",
    "[[[0.5]]]", "0.5j", "np.int8(1)", "np.array(0.25)", "np.array([0, 1])", "[0.2, np.nan]",
    "np.array([0.5], dtype=object)", "[]",
]  # fmt: skip


def quantile(rng):
    name = rng.choice(["quantile", "percentile", "nanquantile", "nanpercentile"])
    dtypes = REAL * 3 + ["?", "O", "O", "O", "m8[s]", "M8[D]", "c16", "S1", "T"]
    a, shape = operand(rng, dtypes, long=0.25)
    chosen = axis(rng, len(shape), several=0.2)
    top = 100 if "percentile" in name else 1
    q = [rng.choice([0, 1, 0.5, 0.25, 0.75, 0.1, 0.9, 1 / 3, 0.999]) * top for _ in range(12)]
    count = rng.choice([0, 1, 2, 3, 3, 12])
    chance = rng.random()
    if chance < 0.45:
        q, levels = repr(q[0]), ()
    elif chance < 0.88:
        q, levels = repr(q[:count]), (count,)
        q = rng.choice([q, q, f"np.array({q}, dtype='f4')"])
    else:
        q, levels = rng.choice(ODD_LEVELS + [f"np.array([{q[:3]}, {q[3:6]}])"]), ()
    weighted = rng.random() < 0.15
    weights = along(shape, chosen) if rng.random() < 0.4 else shape
    weights = array(rng, rng.choice(["i8", "f8", "f4", "u1", "O"]), weights, 0.2)
    if rng.random() < 0.8:
        weights = f"np.abs({weights})"
    # The only method that has weights.
    method = "inverted_cdf"
    if not weighted or rng.random() < 0.05:
        method = rng.choice(ESTIMATES * 2 + ["Linear"])
    text = v.keywords(
        rng,
        axis=(0.7, chosen),
        overwrite_input=(0.2, flag(rng)),
        method=(1 if weighted else 0.5, repr(method)),
        keepdims=(0.2, flag(rng)),
        weights=(weighted, weights),
    )
    lines = ""
    if rng.random() < 0.1:
        used = chosen if "axis=" in text else "None"
        size = (*levels, *reduced(shape, used, "keepdims=True" in text))
        lines = f"out = {output(rng, size)}\n"
        text += ", out=out"
    if "overwrite_input" in text:
        lines += f"a = {a}\n"
        a = "a"
    return f"{lines}np.{name}({array_like(rng, a)}, {q}{text})"


def clipping(rng):
    dtype = rng.choice(NUMBERS * 3 + ["O", "O", "m8[s]", "M8[D]", "S3", "U2", "T"])
    a, shape = operand(rng, [dtype])

    def limit():
        if rng.random() < 0.6:
            return rng.choice(["None", *(value(rng, dtype) for _ in range(3))])
        other = dtype if rng.random() < 0.5 else rng.choice(NUMBERS)
        return array(rng, other, v.broadcastable(rng, shape))

    # Only the function also has the older names.
    names = ("min", "max") if rng.random() < 0.9 else ("a_min", "a_max")
    options = given(
        rng,
        **{name: (0.95, limit()) for name in names},
        dtype=(0.06, v.dtype(rng, swapped=0)),
        casting=(0.06, rng.choice(["'unsafe'", "'no'", "'same_kind'"])),
    )
    lines = ""
    if rng.random() < 0.2:
        out = output(rng, shape)
        lines, options["out"] = f"out = {out}\n", "out"
        if rng.random() < 0.3:
            lines, a = f"a = {a}\n", "a"
            options["out"] = rng.choice(["a", "a", "a[::-1]", "a.T"])
        elif rng.random() < 0.2 and out not in ODD_OUTPUTS:
            options["where"] = mask(rng, shape)
    return lines + call(rng, "clip", a, options)


# Differences, integrals and signals ------------------------------------------


def differences(rng):
    """`diff` and `ediff1d`."""
    dtype = rng.choice(NUMBERS + FLOATING * 2 + ["O", "O", "M8[D]", "M8[s]", "m8[s]", "S3"])
    a, shape = operand(rng, [dtype], rng.choice([None, 1, 2]))

    def end(shape):
        """What comes before or after the array."""
        if rng.random() < 0.4:
            return value(rng, dtype)
        lengths = list(shape)
        if shape:
            lengths[rng.randrange(len(shape))] = rng.randint(0, 3)
        return array(rng, dtype if rng.random() < 0.6 else rng.choice(NUMBERS), tuple(lengths))

    if rng.random() < 0.3:
        text = v.keywords(rng, to_end=(0.4, end((1,))), to_begin=(0.4, end(shape)))
        return f"np.ediff1d({array_like(rng, a)}{text})"
    text = v.keywords(
        rng,
        n=(0.5, rng.choice(["1", "2", "3", "0", "-1", "1.0", "np.int8(2)", "40"])),
        axis=(0.5, axis(rng, len(shape), none=0.05)),
        prepend=(0.2, end(shape)),
        append=(0.2, end(shape)),
    )
    return f"np.diff({array_like(rng, a)}{text})"


def slopes(rng):
    """`gradient` and `trapezoid`."""
    dtype = rng.choice(NUMBERS + FLOATING * 2 + ["O", "M8[D]", "M8[s]", "m8[s]"])
    # There have to be two or three points along each axis.
    shape = tuple(rng.randint(2, 6) for _ in range(rng.choice([1, 1, 2, 3])))
    shape = shape if rng.random() < 0.9 else v.shape(rng)
    a = array_like(rng, array(rng, dtype, shape))
    if rng.random() < 0.3:
        x = array(rng, rng.choice(REAL + ["c16", "M8[s]"]), rng.choice([shape, shape[-1:], (3,)]))
        chosen = axis(rng, len(shape), none=0.05)
        text = v.keywords(rng, x=(0.5, x), dx=(0.4, v.number(rng)), axis=(0.5, chosen))
        return f"np.trapezoid({a}{text})"
    chosen = axis(rng, len(shape), several=0.2)
    spacings = []
    if rng.random() < 0.7:
        # They belong to the axes in the order of the argument.
        for n in [5] if rng.random() < 0.05 else along(shape, chosen):
            lengths = (n,) if rng.random() < 0.97 else (n, 1)
            points = array(rng, rng.choice(REAL + ["m8[s]"]), lengths, 0.2)
            spacings.append(v.number(rng) if rng.random() < 0.4 else points)
    edge_order = rng.choice(["1", "2", "2", "2"] * 3 + ["0", "3", "1.0", "None"])
    text = v.keywords(rng, axis=(chosen != "None", chosen), edge_order=(0.4, edge_order))
    return f"np.gradient({', '.join([a, *spacings])}{text})"


def exact(rng, dtype, shape, infinities=False):
    """An array of small numbers, of which all sums of products are exact.

    The library for matrices adds in an order of its own. If there are infinities as well as
    NaN, warnings depend on it too.
    """
    count, step = math.prod(shape), rng.choice([1, 3, 5, 7])
    special = dtype[0] in "fc" and count <= 8 and rng.random() < 0.2
    if special or dtype[0] in "SO" or (count <= 8 and dtype[0] in "?iu"):
        choices = [str(n) for n in range(0 if dtype[0] in "u?" else -3, 5)]
        if special:
            choices += ["np.nan", "-0.0"] + ["np.inf", "-np.inf"] * infinities
            if dtype[0] == "c":
                choices += ["2 - 1j", f"complex({'np.inf' if infinities else 1}, np.nan)"]
        data = v.nested(rng, shape, lambda: rng.choice(choices))
        return v.laid_out(rng, f"np.array({data}, dtype={dtype!r}).reshape({shape})", shape, 0.3)
    offset = 0 if dtype[0] in "u?M" else rng.choice([0, 1, 3])
    text = f"np.arange({count}).reshape({shape}) * {step} % {rng.choice([2, 5, 8])} - {offset}"
    if dtype[0] == "c":
        text = f"({text}) * {rng.choice(['1j', '(1 - 2j)', '(0.5 + 1j)'])}"
    elif dtype[0] == "f":
        text = f"({text}) * {rng.choice(['1.0', '0.5', '-0.25'])}"
    return v.laid_out(rng, f"({text}).astype({dtype!r})", shape, 0.3)


CORRELATE_MODES = ["'full'", "'same'", "'valid'"] * 8 + [
    "0", "1", "2", "3", "'f'", "'Valid'", "None", "'foo'", "-1", "2.0",
]  # fmt: skip


def correlations(rng):
    """`correlate` and `convolve`, or `cov` and `corrcoef`."""
    if rng.random() < 0.6:
        dtypes = NUMBERS + ["f8", "f4", "c16", "c8", "O"] * 2
        lengths = [1, 2, 3, 5, 8, 12, 17, 40]
        if rng.random() < 0.2:
            dtypes, lengths = ["S1", "m8[s]", "M8[D]", "i4"], [0, 1, 2]
        a, b = (exact(rng, rng.choice(dtypes), (rng.choice(lengths),), True) for _ in range(2))
        if rng.random() < 0.3:
            # The library does not know these types, so that any numbers do.
            dtype = rng.choice(["f2", "i1", "i4", "i8", "u8", "?", "O"])
            a, b = (array(rng, dtype, (rng.choice(lengths),)) for _ in range(2))
        a, b = array_like(rng, a), array_like(rng, b)
        text = v.keywords(rng, mode=(0.7, rng.choice(CORRELATE_MODES)))
        return f"np.{rng.choice(['correlate', 'convolve'])}({a}, {b}{text})"
    # Means are exact if there is a power of two of observations.
    n = rng.choice([1, 2, 4, 4, 8])
    dtypes = ["i8", "f8", "f4", "c16", "u1", "?", "f2", "O"]
    shape = rng.choice([(n,), (2, n), (3, n), (4, n), (1, n)])
    if rng.random() < 0.1:
        shape = rng.choice([(0, n), (2, 0), (2, 2, n), ()])
    other = rng.choice([(n,), (2, n), (1, n)]) if rng.random() < 0.95 else (1, n + 1)
    text = ""
    if rng.random() < 0.3 and len(shape) == 2:
        rowvar = rng.choice(["False", "0", "np.False_"])
        shape, other, text = shape[::-1], other[::-1], f", rowvar={rowvar}"
    if rng.random() < 0.3:
        other = other if rng.random() < 0.95 else (1, *other)
        text = f", {exact(rng, rng.choice(dtypes), other)}{text}"
    text += v.keywords(rng, dtype=(0.15, repr(rng.choice(["f4", "c16", "f8", "i8", "f2", "O"]))))
    name = "corrcoef"
    if rng.random() < 0.6:
        name = "cov"
        weights = [f"np.ones({n}, int)", f"np.arange({n}) % 2", f"[3] * {n}", f"np.full({n}, 0.5)"]
        weights += [f"np.full({n}, -1)"] if rng.random() < 0.1 else []
        text += v.keywords(
            rng,
            bias=(0.2, flag(rng)),
            ddof=(0.2, rng.choice(["0", "1", "2", "1.0", "0.5", "None", "10"])),
            fweights=(0.15, rng.choice(weights * 3 + ["[-1]", "[[1]]", "2"])),
            aweights=(0.15, rng.choice(weights * 3 + ["[-1.0]", "[[1.0]]", "[1, 2, 3]"])),
        )
    # The signs of zeros depend on the order of additions.
    return f"np.{name}({exact(rng, rng.choice(dtypes), shape)}{text}) + 0"


def interpolation(rng):
    n = rng.choice([1, 2, 3, 5, 9, 9, 17, 0])
    xp = array(rng, rng.choice(REAL), (n,), 0.3)
    if rng.random() < 0.85:
        xp = f"np.sort({xp})"
    count = n if rng.random() < 0.97 else n + 1
    fp = array(rng, rng.choice(REAL + ["c16", "c8", "?"]), (count,), 0.3)
    x, _ = operand(rng, REAL * 2 + ["?", "c16", "O"])
    if rng.random() < 0.2:
        x = f"np.float64({rng.choice(v.FLOAT_EDGES)})"
    text = v.keywords(
        rng,
        left=(0.2, v.number(rng)),
        right=(0.2, v.number(rng)),
        period=(0.15, rng.choice(["10", "0", "-3", "2.5", "None", "360", "np.nan", "np.inf"])),
    )
    return f"np.interp({', '.join(array_like(rng, argument) for argument in (x, xp, fp))}{text})"


def signals(rng):
    """`unwrap` and window functions."""
    if rng.random() < 0.5:
        dtypes = REAL + v.FLOATS * 2 + ["O", "?", "c16", "m8[s]"]
        a, shape = operand(rng, dtypes, rng.choice([None, 1, 2]))
        periods = ["360", "7", "255", "4", "2.5", "-3", "0", "np.float32(3)", "np.int8(5)"]
        text = v.keywords(
            rng,
            discont=(0.3, v.number(rng)),
            axis=(0.5, axis(rng, len(shape), none=0.05)),
            period=(0.5, rng.choice(periods)),
        )
        return f"np.unwrap({array_like(rng, a)}{text})"
    points = rng.choice([rng.randint(-2, 3), rng.randint(0, 40)])
    if rng.random() < 0.3:
        points = rng.choice([
            "300", "5.5", "np.int8(12)", "np.float32(2.5)", "True", "np.nan", "[3]", "None", "'4'",
        ])  # fmt: skip
    name = rng.choice(["bartlett", "blackman", "hamming", "hanning", "kaiser"])
    beta = f", {rng.choice(['0', '14.0', '8.6', v.number(rng)])}" if name == "kaiser" else ""
    return f"np.{name}({points}{beta})"


# Histograms ------------------------------------------------------------------

ESTIMATORS = ["auto", "fd", "doane", "scott", "stone", "rice", "sturges", "sqrt"]


def edges(rng, dtypes=REAL):
    """The argument `bins`."""
    chance = rng.random()
    if chance < 0.35:
        return str(rng.choice([1, 2, 3, 7, 10, 50]))
    if chance < 0.6:
        return repr(rng.choice(ESTIMATORS))
    if chance < 0.9:
        points = finite(rng, dtypes, (rng.choice([1, 2, 3, 5, 8]),))
        return f"np.sort({points})" if rng.random() < 0.85 else points
    return rng.choice([
        "0", "-1", "2.5", "None", "'foo'", "[]", "[[1, 2]]", "np.int8(3)", "np.array(4)", "True",
        "[3]", "[np.nan, 1]", "range(4)",
    ])  # fmt: skip


def limits(rng):
    """The argument `range`."""
    if rng.random() < 0.15:
        return rng.choice([
            "(1, 0)", "(np.nan, 1)", "(0, np.inf)", "(1,)", "5", "[0, 1, 2]", "(None, 1)",
            "np.array([0, 4])", "(0, True)", "('0', '1')",
        ])  # fmt: skip
    return repr(tuple(sorted(rng.choice([0, 1, -5, 2.5, 100, -0.1, 7]) for _ in range(2))))


def finite(rng, dtypes, shape):
    """An array of small numbers, mostly."""
    dtype = rng.choice(dtypes)
    if dtype == "O" or 0 in shape or rng.random() < 0.2:
        return array(rng, dtype, shape)

    def number():
        low = 0 if dtype[0] == "u" else -9
        if dtype[0] in "iu?mM" or rng.random() < 0.5:
            return str(rng.randint(low, 9))
        return str(round(rng.uniform(low, 9), 1))

    text = f"np.array({v.nested(rng, shape, number)}, dtype={dtype!r})"
    return v.laid_out(rng, text, shape, 0.4)


def histograms(rng):
    name = rng.choice(["histogram", "histogram", "histogram", "histogram_bin_edges"])
    shape = v.shape(rng, rng.choice([1, 1, 1, 2, 0]))
    dtype = rng.choice(REAL * 2 + ["?", "c16", "O", "O", "M8[D]", "m8[s]"])
    a = finite(rng, [dtype], shape)
    if rng.random() < 0.2:
        shape = long_shape(rng, 1)
        a = long_array(rng, rng.choice(REAL), shape)
    elif rng.random() < 0.02:
        # `histogram` takes this many at once.
        a, shape = f"np.arange(140000) % {rng.choice([97, 65535])} * 0.7", (140000,)
    weights = array(rng, rng.choice(["f8", "f8", "i8", "f4", "c16", "?", "O"]), shape)
    bins = edges(rng, [dtype] if dtype[0] in "mM" else REAL)
    options = {"bins": (0.8, bins), "range": (0.3, limits(rng)), "weights": (0.2, weights)}
    if name == "histogram":
        options["density"] = (0.3, flag(rng))
    return f"np.{name}({array_like(rng, a)}{v.keywords(rng, **options)})"


def grids(rng):
    """Histograms with several dimensions."""
    dtypes = REAL * 2 + ["?", "O"]
    count, ndim = rng.choice([0, 1, 3, 6, 20]), rng.choice([1, 2, 2, 3])
    samples = finite(rng, dtypes, (count, ndim))
    if rng.random() < 0.3:
        samples = f"[{', '.join(finite(rng, dtypes, (count,)) for _ in range(ndim))}]"
    name = "histogramdd"
    if rng.random() < 0.5:
        name, ndim = "histogram2d", 2
        lengths = [(count,), (count,) if rng.random() < 0.97 else (2,)]
        samples = ", ".join(finite(rng, dtypes, shape) for shape in lengths)

    def each(argument):
        texts = [argument(rng) for _ in range(ndim if rng.random() < 0.95 else 1)]
        return f"[{', '.join(texts)}]"

    bins = edges(rng) if rng.random() < 0.4 else each(edges)
    text = v.keywords(
        rng,
        # There are no estimators here.
        bins=(0.8, bins if "'" not in bins or rng.random() < 0.1 else "4"),
        range=(0.3, each(limits)),
        density=(0.3, flag(rng)),
        weights=(0.25, array(rng, rng.choice(["f8", "i8", "f4", "c16"]), (count,))),
    )
    return f"np.{name}({samples}{text})"


def counting(rng):
    """`digitize` and `bincount`."""
    if rng.random() < 0.5:
        dtypes = REAL + ["?", "O", "M8[D]", "S3", "c16"]
        dtype = rng.choice(dtypes)
        bins = array(rng, dtype, (rng.choice([0, 1, 2, 3, 5, 9]),), 0.2)
        bins = rng.choice([f"np.sort({bins})", f"np.sort({bins})", f"np.sort({bins})[::-1]", bins])
        x, _ = operand(rng, [dtype] if rng.random() < 0.7 else dtypes)
        text = v.keywords(rng, right=(0.4, flag(rng)))
        return f"np.digitize({array_like(rng, x)}, {array_like(rng, bins)}{text})"
    n = rng.choice([0, 1, 3, 8, 20])
    low = -1 if rng.random() < 0.05 else 0
    dtype = rng.choice(v.INTEGERS + ["i8"] * 5 + ["?", "f8", "O"])
    x = f"np.array({[rng.randint(low, 6) for _ in range(n)]}, dtype={dtype!r})"
    x = v.laid_out(rng, x, (n,), 0.4)
    dtype = rng.choice(REAL * 4 + ["?", "O", "c16", "S3", "M8[D]"])
    weights = array(rng, dtype, (n if rng.random() < 0.95 else 2,))
    minlength = rng.choice(["0", "1", "4", "10", "-1", "None", "np.int8(9)", "2.0", "'3'"])
    options = given(rng, weights=(0.5, weights), minlength=(0.4, minlength))
    return f"np.bincount({array_like(rng, x)}{arguments(rng, 'weights minlength', options)})"


# Functions of single elements ------------------------------------------------

SINGLE = FLOATING * 3 + v.INTEGERS + ["?", "O"]
TOLERANCES = [
    "0", "1e-3", "1", "np.nan", "np.inf", "-1", "np.float32(0.1)", "[0.1]", "0.5",
    "np.timedelta64(1, 's')",
]  # fmt: skip
DECIMALS = "0 1 2 3 -1 -2 20 -20 400 None 1.0 np.int8(1) True '1'".split()


def comparisons(rng):
    """`isclose`, `allclose`, `array_equal` and `array_equiv`."""
    a, shape = operand(rng, SINGLE + ["m8[s]", "M8[D]", "S3", "T", RECORDS[1]])
    chance, lines = rng.random(), ""
    if chance < 0.05:
        lines, a, b = f"a = {a}\n", "a", "a"
    elif chance < 0.2:
        b = a
    elif chance < 0.4:
        b = f"({a} {rng.choice(['+ 1e-9', '* 1.00001', '+ 1', '+ np.nan'])})"
    elif chance < 0.8:
        b = array(rng, rng.choice(SINGLE), v.broadcastable(rng, shape))
    else:
        b, _ = operand(rng, SORTABLE)
    name = rng.choice("isclose isclose allclose array_equal array_equal array_equiv".split())
    options = {}
    if name != "array_equiv":
        options["equal_nan"] = (0.4, flag(rng))
    if name.endswith("close"):
        options["rtol"] = (0.3, rng.choice(TOLERANCES))
        options["atol"] = (0.3, rng.choice(TOLERANCES))
    a, b = array_like(rng, a), array_like(rng, b)
    return f"{lines}np.{name}({a}, {b}{v.keywords(rng, **options)})"


def elements(rng):
    """Functions of each element."""
    a, shape = operand(rng, SINGLE * 4 + ["m8[s]", "M8[D]", "S3"])
    name = rng.choice(
        "sinc i0 angle angle real_if_close real_if_close nan_to_num nan_to_num around round round"
        " fix".split()
    )
    if name in ("around", "round", "fix"):
        options = given(rng, decimals=(0 if name == "fix" else 0.7, rng.choice(DECIMALS)))
        lines = ""
        if rng.random() < 0.15:
            lines, options["out"] = f"out = {output(rng, shape)}\n", "out"
        return lines + call(rng, name, a, options)
    options, lines = {}, ""
    if name == "angle":
        options = {"deg": (0.5, flag(rng))}
    elif name == "real_if_close":
        if rng.random() < 0.7:
            a = f"({a} + {rng.choice(['1e-14j', '0j', '1e-7j'])})"
        options = {"tol": (0.4, rng.choice("1000 0.1 1 1e10 0 -1 np.nan".split()))}
    elif name == "nan_to_num":
        options = {n: (0.3, v.number(rng)) for n in ("nan", "posinf", "neginf")}
        options["copy"] = (0.3, flag(rng))
        # Without a copy, the array itself changes.
        lines, a = f"a = {a}\n", "a"
    return f"{lines}np.{name}({array_like(rng, a)}{v.keywords(rng, **options)})"


def bits(rng):
    """`packbits` and `unpackbits`."""
    orders = ["'big'", "'little'"] * 4 + ["'Little'", "None", "0", "'b'"]
    if rng.random() < 0.5:
        a, shape = operand(rng, ["?"] * 4 + v.INTEGERS + ["f8", "O"], long=0.3)
        options = given(
            rng, axis=(0.6, axis(rng, len(shape))), bitorder=(0.3, rng.choice(orders))
        )
        return f"np.packbits({array_like(rng, a)}{arguments(rng, 'axis bitorder', options)})"
    a, shape = operand(rng, ["u1"] * 20 + ["i1", "?", "f8"], long=0.3)
    counts = ["None", "0", "-1", "-9", "1.0", "-1000"]
    if 0 not in shape:
        # NumPy does not write the zeros if there are no bits at all.
        counts += ["1", "5", "8", "17", "100"] * 2
    options = given(
        rng,
        axis=(0.6, axis(rng, len(shape))),
        count=(0.4, rng.choice(counts)),
        bitorder=(0.3, rng.choice(orders)),
    )
    return f"np.unpackbits({array_like(rng, a)}{arguments(rng, 'axis count bitorder', options)})"


# Along axes ------------------------------------------------------------------

ALONG_AXIS = [
    "np.sum", "np.sort", "np.cumsum", "np.ptp", "np.median", "np.argmax", "np.diff", "np.diag",
    "len", "lambda x: x.mean()", "lambda x: x[:2]", "lambda x: x[0]", "lambda x: x[::-1]",
    "lambda x: [1, 2.5]", "lambda x: x[:, None]", "lambda x: None", "lambda x: 'abc'",
    "lambda x: np.outer(x, x)", "lambda x: x > 1", "lambda x: np.asmatrix(x)", "lambda x: x[()]",
    "lambda x: np.array([]) if x[0] else x",
]  # fmt: skip
OVER_AXES = [
    "np.sum", "np.max", "np.median", "np.cumsum", "np.sort", "np.argmin", "np.mean",
    "lambda a, axis: a", "lambda a, axis: a.sum()", "lambda a, axis: a[0]",
    "lambda a, axis: a.sum(axis, keepdims=True)",
]  # fmt: skip


def along_axes(rng):
    """`apply_along_axis` and `apply_over_axes`."""
    dtypes = NUMBERS * 2 + ["O", "S3", "M8[D]"]
    a, shape = operand(rng, dtypes, rng.choice([None, 2, 3]), long=0.05)
    a = array_like(rng, a)
    if rng.random() < 0.3:
        axes = axis(rng, len(shape), none=0.03, several=0.6)
        return f"np.apply_over_axes({rng.choice(OVER_AXES)}, {a}, {axes})"
    function, text = rng.choice(ALONG_AXIS), ""
    if rng.random() < 0.15:
        function = "lambda x, k, m=1: x * k + m"
        text = f", {v.number(rng)}" + v.keywords(rng, m=(0.5, v.number(rng)))
    return f"np.apply_along_axis({function}, {axis(rng, len(shape), none=0.03)}, {a}{text})"


PAD_MODES = {
    "constant": "constant_values",
    "edge": None,
    "linear_ramp": "end_values",
    "maximum": "stat_length",
    "mean": "stat_length",
    "median": "stat_length",
    "minimum": "stat_length",
    "reflect": "reflect_type",
    "symmetric": "reflect_type",
    "wrap": None,
    "empty": None,
}
PAD_FUNCTIONS = [
    "lambda x, width, axis, options: x.fill(axis)",
    "lambda x, width, axis, options: x.__setitem__(slice(0, width[0]), options.get('value', 7))",
]


def padding(rng):
    dtypes = NUMBERS * 2 + v.FLOATS + ["O", "M8[D]", "m8[s]", "S3", "U2", *RECORDS]
    dtype = rng.choice(dtypes)
    a, shape = operand(rng, [dtype], long=0.03)

    def pairs(one):
        """One value for all, two for all, or two for each axis."""
        chance = rng.random()
        if chance < 0.35:
            return one()
        if chance < 0.65 or not shape:
            return f"({one()}, {one()})"
        if chance < 0.75:
            return f"(({one()},),)"
        return f"[{', '.join(f'({one()}, {one()})' for _ in shape)}]"

    widths = [0, 1, 1, 2, 3, 5, 9] if len(shape) < 4 else [0, 1, 2]
    width = pairs(lambda: str(rng.choice(widths)))
    if rng.random() < 0.1:
        width = rng.choice([
            "-1", "1.5", "{0: 1}", "{-1: (2, 0)}", "{0: (1, 2), 1: 3}", "{5: 1}", "None", "[]",
            "np.array([1, 2])", "[1, 2, 3]", "[[1], [2]]", "np.uint8(1)", "(1, -1)", "True", "'1'",
            "[[1, 2], [0, -1]]",
        ])  # fmt: skip
    if rng.random() < 0.06:
        function = rng.choice(PAD_FUNCTIONS)
        return f"np.pad({a}, {width}, {function}{v.keywords(rng, value=(0.5, '3'))})"
    mode = rng.choice(list(PAD_MODES))
    text = f", {rng.choice(['', 'mode='])}{mode!r}"
    if mode == "constant" and rng.random() < 0.5:
        text = ""
    if rng.random() < 0.01:
        text = ", 'Edge'"
    option = PAD_MODES[mode]
    if rng.random() < 0.03:
        option = rng.choice(["stat_length", "end_values", "foo"])
    if option == "reflect_type":
        reflect_type = rng.choice(["'even'", "'odd'", "'odd'", "1"])
        text += v.keywords(rng, reflect_type=(0.6, reflect_type))
    elif option == "stat_length":
        lengths = pairs(lambda: str(rng.choice([1, 2, 3, 3, 10, 0])))
        text += v.keywords(rng, stat_length=(0.6, rng.choice([lengths] * 9 + ["None", "-1"])))
    elif option:
        text += v.keywords(rng, **{option: (0.6, pairs(lambda: value(rng, dtype)))})
    code = f"np.pad({array_like(rng, a)}, {width}{text})"
    # Nobody writes to the new elements.
    return f"{code}.shape" if mode == "empty" else code


# Anything ---------------------------------------------------------------------

# What can be passed after the first argument.
PARAMETERS = {
    **dict.fromkeys(["sort", "argsort"], "axis kind order stable descending"),
    **dict.fromkeys(["partition", "argpartition"], "kth axis kind order"),
    **dict.fromkeys(["argmax", "argmin", "nanargmax"], "axis out keepdims"),
    # Without an output, `clip` leaves the elements uninitialised that `where` excludes.
    "clip": "min max out dtype casting",
    **dict.fromkeys(["sum", "prod", "nansum"], "axis dtype out keepdims initial where"),
    **dict.fromkeys(["max", "min", "nanmin"], "axis out keepdims initial where"),
    # NumPy crashes if the output has no dimensions.
    **dict.fromkeys(["cumsum", "cumprod"], "axis dtype"),
    **dict.fromkeys(["cumulative_sum", "cumulative_prod"], "axis dtype include_initial"),
    **dict.fromkeys(["all", "any"], "axis out keepdims where"),
    **dict.fromkeys(["mean", "nanmean"], "axis dtype out keepdims where"),
    **dict.fromkeys(["var", "std"], "axis dtype out ddof keepdims where mean correction"),
    **dict.fromkeys(["correlate", "convolve"], "v mode"),
    **dict.fromkeys(["median", "nanmedian"], "axis out overwrite_input keepdims"),
    "quantile": "q axis out overwrite_input method keepdims weights",
    "nanpercentile": "q axis out overwrite_input method keepdims weights",
    "searchsorted": "v side sorter",
    "round": "decimals out",
    "lexsort": "axis",
    "sort_complex": "",
    "unique": "return_index return_inverse return_counts axis equal_nan sorted",
    "isin": "test_elements assume_unique invert kind",
    "intersect1d": "ar2 assume_unique return_indices",
    "count_nonzero": "axis keepdims",
    "ptp": "axis out keepdims",
    "average": "axis weights returned keepdims",
    "diff": "n axis prepend append",
    "ediff1d": "to_end to_begin",
    "gradient": "",
    "trapezoid": "x dx axis",
    "histogram": "bins range density weights",
    "histogramdd": "bins range density weights",
    "digitize": "bins right",
    "bincount": "weights minlength",
    "cov": "y rowvar bias ddof fweights aweights",
    "corrcoef": "y rowvar",
    "interp": "xp fp left right period",
    "unwrap": "discont axis period",
    "nan_to_num": "copy nan posinf neginf",
    "isclose": "b rtol atol equal_nan",
    "array_equal": "a2 equal_nan",
    "array_equiv": "a2",
    "packbits": "axis bitorder",
    "unpackbits": "axis count bitorder",
    "pad": "pad_width mode constant_values",
    "sinc": "",
    "i0": "",
    "angle": "deg",
    "fix": "out",
    "kaiser": "beta",
    "hanning": "",
}
ANYTHING = [
    "None", "'a'", "''", "b'x'", "1.5", "-1", "0", "1", "2", "True", "[]", "()", "(1,)", "[0, 1]",
    "{}", "{'a': 1}", "1j", "-(10**30)", "...", "slice(2)", "range(3)", "np.nan", "np.float32",
    "'f4'", "'M8'", "np.dtype('i4,f8')", "np.int8(1)", "np.float64(1.5)", "np.str_('left')",
    "np.array(1)", "np.array(None)", "np.array([1.5, 2])", "np.zeros((0, 2))",
    "np.zeros((2, 2), 'O')", "np.array(['a', 'b'])", "np.array([True, False])",
    "np.array(['b'], 'T')", "np.array(3, '>i2')", "np.datetime64('NaT')",
    "np.zeros(2, [('a', 'i4')])", "[None]", "[[1, 2], [3]]", "np.ma.masked", "iter([1, 2])",
]  # fmt: skip


def anything(rng):
    """Arguments that make no sense: which mistake is reported, and how?"""
    name = rng.choice(list(PARAMETERS))
    names = PARAMETERS[name].split()
    # The first one often is required.
    given = {
        n: rng.choice(ANYTHING) for n in names if rng.random() < (0.8 if n == names[0] else 0.4)
    }
    text = arguments(rng, METHODS.get(name, PARAMETERS[name]), given)
    a, _ = operand(rng, KEYS if name == "lexsort" else SORTABLE, long=0)
    if name in ("correlate", "convolve", "cov", "corrcoef"):
        a = exact(rng, rng.choice(["i8", "f4", "c16"]), (4,))
        text += ") + (0"
    if name in METHODS and rng.random() < 0.6:
        return f"a = {a}\na.{name}({text.removeprefix(', ')})"
    return f"np.{name}({a if rng.random() < 0.7 else rng.choice(ANYTHING)}{text})"


TOPICS = {
    sorting: 12,
    partitioning: 8,
    searching: 7,
    lexsorting: 4,
    sets: 12,
    reduction: 18,
    statistic: 12,
    many: 1,
    average: 4,
    quantile: 12,
    clipping: 4,
    differences: 4,
    slopes: 5,
    correlations: 5,
    interpolation: 4,
    signals: 3,
    histograms: 7,
    grids: 3,
    counting: 5,
    comparisons: 4,
    elements: 6,
    bits: 4,
    along_axes: 5,
    padding: 10,
    anything: 4,
}


def case(rng):
    [topic] = rng.choices(list(TOPICS), list(TOPICS.values()))
    code = topic(rng)
    chance = rng.random()
    if chance < 0.03:
        # A calculation stops where there would be a warning.
        return f"import warnings\nwarnings.simplefilter('error')\n{code}"
    lines, _, last = code.rpartition("\n")
    if chance < 0.06:
        return f"{lines}\nwith np.errstate(all='raise'):\n    result = {last}".lstrip()
    if chance < 0.1:
        # Casts happen in small pieces, which also changes the groups of additions.
        return f"np.setbufsize({rng.choice([16, 16, 32, 64, 256])})\n{code}"
    if chance < 0.24 and lines.startswith(("a = ", "out = ")):
        # Nothing may happen to the memory between the elements of a view.
        return f"{lines}\n{last}, np.asarray({lines.partition(' ')[0]}.base)"
    return code
