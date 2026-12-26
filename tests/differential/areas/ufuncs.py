"""Universal functions: calls with all arguments, methods, and the settings behind them.

Each of these functions makes code of one sort, which ``fuzz ufuncs.NAME`` runs alone:

    call            every ufunc and dtype, with out, where, casting, order, dtype, signature, subok
    numeric         many random numbers, of which the last bit counts
    overlap         inputs and outputs that share memory
    reduction       reduce, accumulate and reduceat
    at, outer
    resolve_dtypes
    generalized     matmul and its relatives, with axes, axis and keepdims
    linalg          the ufuncs behind np.linalg
    rational        ufuncs with loops for a dtype that is not built in
    extensions      other ufuncs that NumPy's tests define, most of them with core dimensions
    settings        errstate, seterr, seterrcall, setbufsize, for errors of all four kinds
    circumstances   code of the other sorts with such settings
    from_python     frompyfunc
    vectorized      vectorize
    attributes      what ufuncs say about themselves

Python's operators, scalars, and classes that take part in ufuncs are the subject of
``operators``, ``scalars`` and ``overrides``. Some cases come from there.
"""

import ast
import functools
import math
from typing import NamedTuple

import numpy
import values as v
from areas import operators, overrides, scalars

CASTING = ["'no'", "'equiv'", "'safe'", "'same_kind'", "'unsafe'"]
COMPARISONS = ["equal", "not_equal", "less", "less_equal", "greater", "greater_equal"]
CLIP = "_core.umath.clip"


class Kind(NamedTuple):
    """Dtypes that belong together, and the ufuncs for them by their number of inputs."""

    dtypes: list
    ufuncs: dict


NUMBERS = Kind(
    v.NUMBERS,
    {
        1: """
            negative positive absolute sign rint conjugate square sqrt reciprocal invert
            logical_not isfinite isinf isnan signbit floor ceil trunc fabs bitwise_count exp exp2
            expm1 log log2 log10 log1p cbrt sin cos tan arcsin arccos arctan sinh cosh tanh arcsinh
            arccosh arctanh degrees radians deg2rad rad2deg spacing modf frexp _core.umath.real
            _core.umath.imag _core.umath._ones_like
        """.split(),
        2: """
            add subtract multiply divide floor_divide remainder fmod power float_power divmod
            maximum minimum fmax fmin equal not_equal less less_equal greater greater_equal
            logical_and logical_or logical_xor bitwise_and bitwise_or bitwise_xor left_shift
            right_shift arctan2 hypot copysign nextafter logaddexp logaddexp2 heaviside gcd lcm
            ldexp
        """.split(),
        3: [CLIP],
    },
)
TIMES = Kind(
    [*v.TIMES, "m8[s]", "m8[ns]", "m8", "i8", "i2", "u8", "f8", "f4", "?"],
    {
        1: """
            negative positive absolute sign isfinite isinf isnan isnat conjugate square
            _core.umath._ones_like
        """.split(),
        2: """
            add add subtract subtract multiply divide floor_divide remainder divmod maximum minimum
            fmax fmin equal not_equal less less_equal greater greater_equal logical_and power
        """.split(),
        3: [CLIP],
    },
)
OBJECTS = Kind(
    ["O", "O", "O", "O", "i1", "f8", "?", "c16", "U2", "m8[s]", "M8[D]"],
    {
        1: """
            negative positive absolute sign rint conjugate square reciprocal invert logical_not
            floor ceil trunc fabs bitwise_count sqrt exp sin log2 arctan degrees isfinite isnan
        """.split(),
        2: """
            add subtract multiply divide floor_divide remainder fmod power divmod maximum minimum
            fmax fmin equal not_equal less less_equal greater greater_equal logical_and logical_or
            logical_xor bitwise_and bitwise_or bitwise_xor left_shift right_shift arctan2 hypot gcd
            lcm
        """.split(),
        3: [CLIP],
    },
)
TEXT = Kind(
    # Small integers, because strings can be multiplied by them.
    [*v.STRINGS, "T", "T", "T", "T", "i1", "u1", "O"],
    {
        1: """
            strings.isalpha strings.isdigit strings.isspace strings.isalnum strings.islower
            strings.isupper strings.istitle strings.isdecimal strings.isnumeric strings.str_len
        """.split(),
        2: """
            add add multiply equal not_equal less less_equal greater greater_equal maximum minimum
            fmax
        """.split(),
        3: [CLIP],
    },
)


def kind_of(rng):
    return rng.choices([NUMBERS, TIMES, OBJECTS, TEXT], [70, 14, 10, 6])[0]


def ufunc(name):
    """NumPy's own ufunc, to ask for facts about it."""
    found = numpy
    for part in name.split("."):
        found = getattr(found, part)
    return found


@functools.cache
def result_dtypes(name, inputs):
    """The dtypes of the results of a ufunc, or None if it does not work with the inputs.

    This only looks at the table of loops. The ufunc itself should not know of the question,
    since some of its messages depend on the loops that it has already used.
    """
    count = ufunc(name).nout
    if any(dtype[0] in "SUT" for dtype in inputs) and "O" not in inputs:
        # The loops for text are not in the table.
        if any(dtype[0] not in "SUT" for dtype in inputs) and name != "multiply":
            return None
        if ".is" in name or name in COMPARISONS:
            return ["?"] * count
        return ["i8" if ".str" in name else inputs[0]] * count
    unit = next((dtype[2:] for dtype in inputs if dtype[0] in "mM"), "")
    for loop in ufunc(name).types:
        codes, results = loop.split("->")
        if all(takes(code, dtype) for code, dtype in zip(codes, inputs)):
            if "O" in inputs or "O" not in codes:
                return [name_of(code) + (unit if code in "mM" else "") for code in results]
    return None


def name_of(code):
    """The dtype with a one-letter code, like ``i8`` for ``l``."""
    return code if code in "?O" else numpy.dtype(code).str[1:]


def takes(code, dtype):
    """Whether operands of a dtype can be used in place of those of a loop."""
    if code in "mM" and dtype[0] in "mM":
        return code == dtype[0]
    return numpy.can_cast(dtype, code)


def dtypes_for(rng, kind, name, reduction=False):
    """Dtypes for the inputs of a ufunc, with which it usually works, and those of the results."""
    usual = rng.random() < 0.9
    for _ in range(10 if usual else 1):
        inputs = [rng.choice(kind.dtypes) for _ in range(ufunc(name).nin)]
        if reduction or rng.random() < 0.4:
            inputs[1:] = inputs[:1] * (len(inputs) - 1)
        results = result_dtypes(name, tuple(inputs))
        if results:
            return inputs, results
    return inputs, [rng.choice(kind.dtypes) for _ in range(ufunc(name).nout)]


def operands(rng, name, dtypes, shapes):
    """Arrays, or something else that operands can be."""
    if name in ["power", "left_shift"] and "O" in dtypes:
        # Python's integers can have any size.
        return [v.exponents(rng, shape) for shape in shapes]
    return [operand(rng, dtype, shape) for dtype, shape in zip(dtypes, shapes)]


def operand(rng, dtype, shape):
    chosen = rng.random()
    if chosen < 0.1:
        return v.number_like(rng, dtype)
    if chosen < 0.12:
        return v.number(rng)
    if chosen < 0.13:
        others = ["None", "'ab'", "[1, 2]", "[[1], [2]]", "object()", "{}", "range(3)", "b'x'"]
        return rng.choice(others)
    return v.any_array(rng, dtype, shape)


def output(rng, dtype, shape):
    """An array for results that would have the dtype. There is a cast from time to time."""
    chosen = rng.random()
    if chosen < 0.25:
        dtype = rng.choice(v.NUMBERS)
    elif chosen < 0.3:
        dtype = rng.choice([*v.TIMES, "O", "U3", "S5", "T"])
    if rng.random() < 0.04:
        shape = v.shape(rng)
    return v.any_array(rng, dtype, shape, layout=0.4, writeable=rng.random() < 0.95)


# Arguments -------------------------------------------------------------------

DTYPES = [
    "np.float32", "np.int8", "np.bool", "float", "int", "bool", "complex", "object", "'O'", "str",
    "np.dtypes.Float32DType", "np.dtypes.Int16DType", "np.dtype('>f4')", "'m8'", "'M8'", "'m8[s]'",
    "'M8[D]'", "'S'", "'U'", "'U3'", "'V'", "None", "np.number", "np.inexact", "np.generic",
    "np.dtypes.StringDType", "np.dtypes.StringDType()", "'spam'", "3",
]  # fmt: skip


def dtype_argument(rng):
    """A value for `dtype`, which is not always a good one."""
    return v.dtype(rng, swapped=0.02) if rng.random() < 0.75 else rng.choice(DTYPES)


def signature_argument(rng, name):
    """A value for `signature`: the types of a loop, as text or as a tuple with gaps."""
    function = ufunc(name)
    codes = "?bhilefdFDOmM"
    types = "".join(rng.choice(codes) for _ in range(function.nin)) + "->"
    types += "".join(rng.choice(codes) for _ in range(function.nout))
    # The long double of the port is different.
    loops = [loop for loop in function.types if "g" not in loop.lower()]
    if loops and rng.random() < 0.8:
        types = rng.choice(loops)
    chosen = rng.random()
    if chosen < 0.5:
        return repr(types)
    if chosen < 0.6:
        wrong = [types[:-1], types[0], (types[0],), (None,), None, (), 3, types.encode()]
        return repr(rng.choice(wrong))
    items = [None if rng.random() < 0.4 else code for code in types.replace("->", "")]
    if rng.random() < 0.1:
        items.append(rng.choice([None, "d"]))
    return repr(tuple(items))


def where_argument(rng, shape):
    if rng.random() < 0.9:
        return v.array(rng, "?", v.broadcastable(rng, shape), 0.3)
    return rng.choice(
        ["True", "False", "None", "np.True_", "1", "[True]", "np.array([0, 1])", "'a'"]
    )


def options(rng, name, dtypes, shape):
    """Statements that make arrays for the results, and all arguments after the inputs.

    The dtypes are those of the results.
    """
    nout = len(dtypes)
    before, positional, named = "", "", {}
    chosen = rng.random()
    if chosen < 0.3:
        names = [f"out{i}" for i in range(1, nout + 1)] if nout > 1 else ["out"]
        for out, dtype in zip(names, dtypes):
            before += f"{out} = {output(rng, dtype, shape)}\n"
        if nout > 1 and rng.random() < 0.1:
            names[0] = "None"
        if chosen < 0.06:
            positional = ", " + ", ".join(names)
        elif nout == 1 and rng.random() < 0.7:
            named["out"] = "out"
        else:
            named["out"] = f"({', '.join(names)},)"
        if "None" not in names and rng.random() < 0.4:
            # Without `out`, the other elements would be whatever was in the memory.
            named["where"] = where_argument(rng, shape)
    elif chosen < 0.33:
        named["out"] = rng.choice(["None", "...", "(None,)", "(None, None)", "()", "[1]", "(...,)"])
    elif chosen < 0.34:
        named["where"] = "True"
    chosen = rng.random()
    if chosen < 0.12:
        named["dtype"] = dtype_argument(rng)
    elif chosen < 0.21:
        named[rng.choice(["signature", "signature", "sig"])] = signature_argument(rng, name)
    elif chosen < 0.215:
        named |= {"dtype": "'f8'", rng.choice(["signature", "sig"]): "'dd->d'"}
    if "dtype" in named and rng.random() < 0.4:
        named["casting"] = "'unsafe'"
    named |= v.chosen(
        rng,
        casting=(0.1, casting_argument(rng)),
        order=(0.08, order_argument(rng)),
        subok=(0.05, rng.choice(["True", "False", "False", "False", "1", "None"])),
        axis=(0.002, "0"),
        keepdims=(0.002, "True"),
        extobj=(0.002, "[8192, 0, None]"),
    )
    return before, positional + v.shuffled(rng, named)


def casting_argument(rng):
    if rng.random() < 0.95:
        return rng.choice(CASTING)
    return rng.choice(["'spam'", "None", "'same_value'", "1", "'Unsafe'"])


def order_argument(rng):
    if rng.random() < 0.95:
        return repr(rng.choice("CFAK"))
    return rng.choice(["'c'", "None", "'Q'", "1", "'KA'"])


# Calls -----------------------------------------------------------------------


def call(rng):
    """A ufunc with some of its arguments."""
    kind = kind_of(rng)
    nin = rng.choices([1, 2, 3], [33, 64, 3])[0]
    name = rng.choice(kind.ufuncs[nin])
    dtypes, results = dtypes_for(rng, kind, name)
    shape = v.shape(rng)
    shapes = [
        shape if nin == 1 and rng.random() < 0.9 else v.broadcastable(rng, shape) for _ in dtypes
    ]
    inputs = operands(rng, name, dtypes, shapes)
    if rng.random() < 0.005 and nin > 1:
        inputs.pop()
    before, after = options(rng, name, results, shape)
    return f"{before}np.{name}({', '.join(inputs)}{after})"


def numeric(rng):
    """Calculations with many numbers, for which there are vector loops and blocks."""
    nin = rng.choice([1, 2])
    name = rng.choice(NUMBERS.ufuncs[nin])
    (first, *rest), _ = dtypes_for(rng, NUMBERS, name)
    n = rng.choice([rng.randrange(1, 40), 65, 130, 257, 1000, 1000, 8200, 20000])
    a = random_numbers(rng, first, n)
    if rng.random() < 0.3:
        return combined(rng, a, first, n)
    others = [
        random_numbers(rng, dtype, n) if rng.random() < 0.7 else v.number_like(rng, dtype)
        for dtype in rest
    ]
    inputs = [a, *others]
    if rng.random() < 0.5:
        rng.shuffle(inputs)
    dtypes = ["f2", "f4", "f8", "c8", "c16", "i4", "u8", "?"]
    named = v.chosen(rng, dtype=(0.05, v.dtype(rng, dtypes)), out=(0.1, f"np.zeros({n}, 'f8')"))
    return f"np.{name}({', '.join(inputs)}{v.shuffled(rng, named)})"


def random_numbers(rng, dtype, n):
    """`n` numbers of all sizes in one dimension, maybe with a step."""
    source = f"np.random.RandomState({rng.randrange(1000)})"
    layout = rng.choice(["", "", "", "[::-1]", "[::2]", "[1:]", "[::3]"])
    if rng.random() < 0.1:
        dtype = v.swapped(rng, dtype, 1)
    n = {"[::2]": 2 * n, "[::3]": 3 * n, "[1:]": n + 1}.get(layout, n)
    kind, size = dtype.lstrip(">")[0], int(dtype.lstrip(">")[1:] or 1)
    if kind == "?":
        return f"({source}.randint(0, 2, {n}) == 1){layout}"
    if kind in "iu" and rng.random() < 0.4:
        return f"({source}.randint(0, 20, {n}){' - 10' * (kind == 'i')}).astype({dtype!r}){layout}"
    if kind in "iu" or rng.random() < 0.3:
        # Every pattern of bits is as likely as others.
        return f"np.frombuffer({source}.bytes({n * size}), {dtype!r}){layout}"
    if rng.random() < 0.2:
        # The order of the operands decides which zero is the larger one.
        numbers = f"[0.0, -0.0, {rng.choice(['1', '-1', 'np.nan', 'np.inf'])}]"
        return f"{source}.choice({numbers}, {n}).astype({dtype!r}){layout}"
    scale = rng.choice(["1", "1", "10", "100", "1e4", "1e-3", "1e9", "1e30", "1e-30"])
    text = f"{source}.{rng.choice(['standard_normal', 'random_sample'])}"
    if kind == "c":
        return f"({text}(({n}, 2)) * {scale}).view('c16')[:, 0].astype({dtype!r}){layout}"
    return f"({text}({n}) * {scale}).astype({dtype!r}){layout}"


def combined(rng, a, dtype, n):
    """A reduction, whose result depends on the order of the additions."""
    name = rng.choice(
        ["add", "add", "add", "multiply", "maximum", "fmin", "logaddexp", "hypot", "subtract"]
    )
    if rng.random() < 0.5:
        shape = rng.choice(
            [(n, 1), (1, n), (n // 5, 5), (3, n // 3), (n // 12, 4, 3), (2, n // 8, 4)]
        )
        a = f"{a}[:{math.prod(shape)}].reshape({shape}, order={rng.choice('CF')!r})"
        axis = v.axis(rng, len(shape), wrong=0)
    else:
        axis = "0"
    method = rng.choice(["reduce", "reduce", "reduce", "accumulate", "reduceat"])
    if method != "reduce" and not axis.lstrip("-").isdigit():
        axis = "-1"
    indices = ", [0]" if method == "reduceat" else ""
    named = v.keywords(rng, dtype=(0.2, v.dtype(rng, ["f4", "f8", "f2", "c8", "i4"])))
    return f"np.{name}.{method}({a}{indices}, axis={axis}{named})"


def overlap(rng):
    """Inputs and outputs that are parts of the same array."""
    kind = kind_of(rng)
    if rng.random() < 0.6:
        length = rng.choice([1, 2, 3, 4, 7, 8, 9, 16, 17, 33])
        shape, own = (2 * length + 4,), (length,)

        def part():
            start = rng.randint(0, 3)
            step = rng.choice([1, 1, 1, 2, -1, -2])
            last = start + abs(step) * (length - 1)
            return f"a[{start}:{last + 1}:{step}]" if step > 0 else f"a[{last}::{step}][:{length}]"
    else:
        length = rng.randint(2, 4)
        shape = own = (length, length)

        def part():
            parts = ["a", "a", "a.T", "a[::-1]", "a[:, ::-1]", "a.T[::-1]", "a[:1]", "a[:, :1]"]
            return rng.choice(parts)

    nin = rng.choices([1, 2], [30, 70])[0]
    name = rng.choice(kind.ufuncs[nin])
    dtypes, _ = dtypes_for(rng, kind, name)
    before = f"a = {v.any_array(rng, dtypes[0], shape, layout=0.2, writeable=True)}\n"
    chosen = rng.random()
    if chosen < 0.12 and nin == 2:
        method = rng.choice(["reduce", "accumulate"])
        out = part() if method == "accumulate" else f"{part()}[0]"
        if method == "reduce" and len(shape) == 1:
            out = "a[1:2].reshape(())"
        return f"{before}np.{name}.{method}({part()}, out={out})"
    if chosen < 0.24:
        operator = rng.choice(["+", "-", "*", "/", "//", "%", "&", "|", "^", ">>"])
        return f"{before}b = {part()}\nb {operator}= {part()}"
    inputs = [part() if rng.random() < 0.9 else operand(rng, dtype, own) for dtype in dtypes]
    if dtypes[0] == "O" and name in ["power", "left_shift"]:
        before = f"a = {v.exponents(rng, shape)}\n"
    outputs = [part() for _ in range(ufunc(name).nout)]
    named = {"out": outputs[0] if len(outputs) == 1 else f"({', '.join(outputs)})"}
    if rng.random() < 0.3:
        named["casting"] = "'unsafe'"
    if rng.random() < 0.2:
        named["where"] = part() if rng.random() < 0.3 else v.array(rng, "?", own, 0.2)
    return f"{before}np.{name}({', '.join(inputs)}{v.shuffled(rng, named)})"


def outer(rng):
    kind = kind_of(rng)
    name = rng.choice(kind.ufuncs[2])
    dtypes, results = dtypes_for(rng, kind, name)
    shapes = [v.shape(rng, rng.randint(0, 2), 3) for _ in range(2)]
    a, b = operands(rng, name, dtypes, shapes)
    if rng.random() < 0.02:
        a = f"np.matrix({a})"
    before, after = options(rng, name, results, shapes[0] + shapes[1])
    return f"{before}np.{name}.outer({a}, {b}{after})"


def resolve_dtypes(rng):
    """Which dtypes a ufunc would work with."""
    kind = kind_of(rng)
    name = rng.choice(kind.ufuncs[rng.choice([1, 2, 2, 2])])
    reducible = ufunc(name).nin == 2 and ufunc(name).nout == 1
    reduction = reducible and rng.random() < 0.3
    inputs, results = dtypes_for(rng, kind, name, reduction)
    texts = [f"np.dtype({v.swapped(rng, dtype, 0.08)!r})" for dtype in inputs]
    outputs = [f"np.dtype({dtype!r})" if rng.random() < 0.3 else "None" for dtype in results]
    # NumPy crashes if results, or the operands of reductions, have the type of a number,
    # and also with reductions of different dtypes.
    if reduction:
        texts[0] = "None"
    else:
        for i in range(len(texts)):
            if rng.random() < 0.15:
                texts[i] = rng.choice(
                    ["int", "float", "complex"] * 8 + ["bool", "None", "np.int8", "'f8'"]
                )
    dtypes = [*texts, *outputs]
    if rng.random() < 0.02:
        dtypes.pop()
    named = v.chosen(
        rng,
        signature=(0.15, signature_argument(rng, name)),
        casting=(0.2, casting_argument(rng)),
        reduction=(1 if reduction else 0 if reducible else 0.03, "True"),
    )
    return f"np.{name}.resolve_dtypes(({', '.join(dtypes)},){v.shuffled(rng, named)})"


# Methods that combine elements -----------------------------------------------

REDUCIBLE = """
    add add add multiply multiply maximum minimum fmax fmin logical_and logical_or logical_xor
    bitwise_and bitwise_or bitwise_xor subtract divide power hypot gcd lcm logaddexp logaddexp2
    equal arctan2 floor_divide remainder left_shift
""".split()
# Those that can only combine one axis at a time.
ORDERED = "subtract divide power arctan2 floor_divide remainder left_shift equal".split()
# The names of all arguments, in order.
PARAMETERS = {
    "reduce": ["array", "axis", "dtype", "out", "keepdims", "initial", "where"],
    "accumulate": ["array", "axis", "dtype", "out"],
    "reduceat": ["array", "indices", "axis", "dtype", "out"],
}


def reduction(rng):
    """``reduce``, ``accumulate`` and ``reduceat`` with everything that they take."""
    kind = kind_of(rng)
    name = rng.choice(REDUCIBLE if rng.random() < 0.85 else kind.ufuncs[2])
    (dtype, _), (result_dtype, *_) = dtypes_for(rng, kind, name, reduction=ufunc(name).nout == 1)
    if name == "power" and dtype == "O":
        # The power of a power of integers, and so on, would need all the memory.
        name = "subtract"
    method = rng.choice(["reduce", "reduce", "reduce", "accumulate", "reduceat"])
    shape = v.shape(rng)
    none = several = 0.02
    if method == "reduce" and name not in ORDERED:
        none, several = 0.15, 0.3
    elif method != "reduce" and not shape and rng.random() < 0.9:
        shape = v.shape(rng, 1)
    axis = v.axis(rng, len(shape), none, several)
    if rng.random() < 0.01:
        axis = rng.choice(
            ["()", "(0, 0)", "1.0", "'0'", "np.int8(0)", "[0]", "np.array(0)", "True"]
        )
    axes = axes_of(axis, len(shape))
    given = {"array": v.any_array(rng, dtype, shape)}
    if rng.random() < 0.03:
        given["array"] = operand(rng, dtype, shape)
    if rng.random() < 0.85:
        given["axis"] = axis
    # The number of results along the axis, if it does not disappear.
    length = None
    if method == "accumulate":
        length = shape[axes[0]] if axes else None
    elif method == "reduceat":
        length = rng.randint(0, 5)
        given["indices"] = segments(rng, length, shape[axes[0]] if axes else 0)
    elif rng.random() < 0.3:
        length = 1
        given["keepdims"] = rng.choice(["True"] * 20 + ["1", "None", "np.True_", "'a'"])
    if method == "reduce":
        initial = [v.number_like(rng, dtype)] * 4
        initial += [v.number(rng), "None", "np._NoValue", v.any_array(rng, dtype, ())]
        given |= v.chosen(
            rng, initial=(0.25, rng.choice(initial)), where=(0.15, where_argument(rng, shape))
        )
        if "where" in given and rng.random() < 0.6:
            given.setdefault("initial", rng.choice(["0", "1", "-1", "2.5", "None"]))
    if rng.random() < 0.2:
        given["dtype"] = dtype_argument(rng)
    before = ""
    if rng.random() < 0.2:
        result = [length if i in axes else n for i, n in enumerate(shape)]
        result = tuple(n for n in result if n is not None)
        before = f"out = {output(rng, result_dtype, result)}\n"
        given["out"] = rng.choice(["out", "out", "(out,)"])
    elif rng.random() < 0.04:
        given["out"] = rng.choice(["None", "...", "(None,)", "()", "[1]"])
    return f"{before}np.{name}.{method}({arranged(rng, PARAMETERS[method], given)})"


def axes_of(axis, ndim):
    """The axes that the source code of an axis argument stands for, as far as they exist."""
    try:
        axes = ast.literal_eval(axis)
    except ValueError:
        return []
    if axes is None:
        return list(range(ndim))
    axes = axes if isinstance(axes, tuple | list) else [axes]
    return [int(a) % ndim for a in axes if -ndim <= int(a) < ndim]


def segments(rng, count, length):
    """The indices for ``reduceat``: usually as many as wanted, and inside of the array."""
    if rng.random() < 0.03:
        return rng.choice(["0", "[[0]]", "None", "[0.5]", "slice(1)", "'a'"])
    low, high = (0, max(length - 1, 0)) if rng.random() < 0.95 else (-length, length)
    indices = [rng.randint(low, high) for _ in range(count)]
    if rng.random() < 0.7:
        return str(indices)
    dtype = rng.choice(["i8", "i1", "i4", ">i8"] if rng.random() < 0.9 else ["u8", "f8"])
    return v.laid_out(rng, f"np.array({indices}, dtype={dtype!r})", (count,), 0.3)


def arranged(rng, names, given):
    """The arguments of a function, of which more or less are given by position."""
    positional = names.index("axis")
    if rng.random() < 0.15:
        positional = rng.randint(0, len(names))
    texts = []
    for name in names[:positional]:
        if name not in given:
            break
        texts.append(given.pop(name))
    return (", ".join(texts) + v.shuffled(rng, given)).removeprefix(", ")


def at(rng):
    """``ufunc.at`` with indices of all sorts."""
    kind = kind_of(rng)
    nin = rng.choices([1, 2], [25, 75])[0]
    name = rng.choice(kind.ufuncs[nin])
    dtypes, _ = dtypes_for(rng, kind, name)
    shape = v.shape(rng, rng.choice([1, 1, 1, 2, 2, 3]))
    chosen, selected = index(rng, shape)
    a = v.any_array(rng, dtypes[0], shape, layout=0.4, writeable=rng.random() < 0.95)
    values = v.broadcastable(rng, selected)
    if len(shape) == 1 and len(selected) == 2:
        # In this case, NumPy does not broadcast the values, but reads what comes after them.
        values = selected
    inputs = operands(rng, name, dtypes, [shape, values])
    if name in ["power", "left_shift"]:
        a = inputs[0]
    if rng.random() < 0.02:
        inputs = inputs * 2 if nin == 1 else inputs[:1]
    return f"a = {a}\nnp.{name}.at({', '.join(['a', chosen, *inputs[1:]])})"


def index(rng, shape):
    """An index for an array, and more or less the shape of what it selects."""
    n = shape[0]
    integers = [rng.randint(-n, n - 1) if n else 0 for _ in range(rng.randint(0, 6))]
    if rng.random() < 0.03:
        integers.append(rng.choice([n, -n - 1, 100]))
    count = len(integers)
    chosen = rng.random()
    if chosen < 0.4:
        first, selected = str(integers), (count,)
    elif chosen < 0.6:
        dtype = rng.choice(["i8", "i8", "i4", "i1", "u1", "u8", ">i8", "f8"])
        text = f"np.array({integers}, dtype={dtype!r})"
        first, selected = v.laid_out(rng, text, (count,), 0.3), (count,)
    elif chosen < 0.7:
        first, selected = str(rng.randint(-n, n)), ()
    elif chosen < 0.8:
        slices = ["slice(None)", "slice(None, None, 2)", "slice(1, None)", "..."]
        first, selected = rng.choice(slices), (n,)
    elif chosen < 0.9:
        first, selected = v.array(rng, "?", (n,), 0.2), (1,)
    else:
        first, selected = f"np.array({[integers, integers]}, dtype=int)", (2, count)
    if len(shape) == 1 or rng.random() < 0.4:
        return first, selected + shape[1:]
    rest, selected = index(rng, shape[1:])
    return f"({first}, {rest[1:-1] if rest.startswith('(') else rest})", selected


# Generalised ufuncs ----------------------------------------------------------

# The core dimensions of all operands.
CORE = {
    "matmul": ["nk", "km", "nm"],
    "vecdot": ["n", "n", ""],
    "matvec": ["mn", "n", "m"],
    "vecmat": ["n", "nm", "m"],
}


PRODUCTS = Kind([*v.NUMBERS, *v.FLOATS, *v.COMPLEX, "O"], {2: list(CORE)})
REAL_PRODUCTS = Kind([*v.INTEGERS, *v.FLOATS, *v.FLOATS, "?", "O"], {2: list(CORE)})


def generalized(rng):
    """``matmul``, ``vecdot``, ``matvec`` and ``vecmat``."""
    name = rng.choice(list(CORE))
    # NumPy destroys memory if it writes complex results of `vecmat` that are not contiguous.
    is_real = name == "vecmat"
    dtypes, results = dtypes_for(rng, REAL_PRODUCTS if is_real else PRODUCTS, name)
    sizes = {letter: rng.choice([0, 1, 1, 2, 2, 3, 3, 4, 5, 9, 17]) for letter in "nkm"}
    loop = v.shape(rng, rng.choice([0, 0, 0, 1, 1, 2]), 3)
    has_axes = rng.random() < 0.3
    is_vector = [name == "matmul" and not has_axes and rng.random() < 0.15 for _ in range(2)]
    shapes, axes = [], []
    for i, letters in enumerate(CORE[name]):
        core = [sizes[letter] for letter in letters]
        if core and rng.random() < 0.02:
            core[0] += 1
        own = loop if i == 2 else v.broadcastable(rng, loop)
        if i < 2 and is_vector[i]:
            own, core = (), [sizes["k"]]
        elif i == 2:
            # The dimension that a vector does not have is missing in the result, too.
            core = [n for n, missing in zip(core, is_vector) if not missing]
        shape, entry = with_core(rng, own, core, has_axes)
        shapes.append(shape)
        axes.append(entry)
    named, before = {}, ""
    if has_axes:
        entries = [entry[0] if len(entry) == 1 and rng.random() < 0.5 else entry for entry in axes]
        named["axes"] = str(entries if axes[2] or rng.random() < 0.3 else entries[:2])
    if name == "vecdot" or rng.random() < 0.05:
        axis = rng.choice(["-1", "-1", "-1", "0", "0", "1", "-2", "None", "(0,)", "'a'"])
        keepdims = rng.choice(["True"] * 6 + ["False", "1"])
        named |= v.chosen(rng, axis=(0 if has_axes else 0.3, axis), keepdims=(0.3, keepdims))
        if named.get("keepdims") == "True":
            shapes[2] = (*shapes[2], 1)
    if rng.random() < 0.25:
        out_dtype = results[0] if rng.random() < 0.7 else rng.choice(PRODUCTS.dtypes)
        out_shape = shapes[2] if rng.random() < 0.95 else v.shape(rng)
        before = f"out = {v.any_array(rng, out_dtype, out_shape, writeable=rng.random() < 0.95)}\n"
        named["out"] = rng.choice(["out", "(out,)"])
    if rng.random() < 0.15:
        named["dtype"] = v.dtype(rng, REAL_PRODUCTS.dtypes) if is_real else dtype_argument(rng)
        if rng.random() < 0.6:
            named["casting"] = "'unsafe'"
    elif rng.random() < 0.05 and not is_real:
        named["signature"] = signature_argument(rng, name)
    named |= v.chosen(
        rng,
        casting=(0.05, casting_argument(rng)),
        order=(0.1, order_argument(rng)),
        subok=(0.05, rng.choice(["True", "False"])),
        where=(0.005, "True"),
    )
    a, b = (v.exact(rng, dtype, shape) for dtype, shape in zip(dtypes, shapes))
    if rng.random() < 0.02:
        a = v.number(rng)
    if rng.random() < 0.1:
        # The product of a matrix with its own transpose takes another path.
        before += f"a = {a}\n"
        a, b = "a", rng.choice(["a.T", "a"])
    return f"{before}np.{name}({a}, {b}{v.shuffled(rng, named)})  # ulps: 1"


def with_core(rng, loop, core, anywhere):
    """The shape of an operand, and the axes with its core dimensions."""
    ndim = len(loop) + len(core)
    places = list(range(len(loop), ndim))
    if anywhere:
        places = rng.sample(range(ndim), len(core))
    rest = iter(loop)
    shape = tuple(core[places.index(i)] if i in places else next(rest) for i in range(ndim))
    entry = tuple(place - ndim if rng.random() < 0.5 else place for place in places)
    if entry and rng.random() < 0.01:
        entry = (rng.choice([7, -9]), *entry[1:])
    return shape, entry


LINALG = """
    det slogdet inv solve solve1 cholesky_lo cholesky_up eigvals eigvalsh_lo eigvalsh_up eigh_lo
    eigh_up eig svd svd_f svd_s qr_r_raw
""".split()


def linalg(rng):
    """The ufuncs behind ``np.linalg``, with diagonal matrices, so that all results are exact."""
    name = f"linalg._umath_linalg.{rng.choice(LINALG)}"
    n = rng.randint(0, 3)
    loop = v.shape(rng, rng.choice([0, 1, 2]), 3)
    dtype = rng.choice(["f4", "f8", "c8", "c16", "f8", "i4", "f2", "O", "?"])
    diagonal = ", ".join(rng.choice(["1", "2", "4", "0.5", "0", "-1"]) for _ in range(n))
    a = f"np.diag([{diagonal}]).astype({dtype!r})" if n else f"np.zeros((0, 0), {dtype!r})"
    if loop:
        a = f"np.broadcast_to({a}, {(*loop, n, n)}).copy()"
    layouts = [
        "{}", "{}", "np.asfortranarray({})", "readonly({})", "unaligned({})",
        "{}.repeat(2, -1)[..., ::2]",
    ]  # fmt: skip
    inputs = rng.choice(layouts).format(a)
    if name.endswith("solve"):
        inputs += f", {v.exact(rng, dtype, (*v.broadcastable(rng, loop), n, rng.randint(0, 2)))}"
    elif name.endswith("solve1"):
        inputs += f", {v.exact(rng, dtype, (*v.broadcastable(rng, loop), n))}"
    axes = [
        "[(-1, -2)]", "[(-2, -1), (-1, -2)]", "[(-2, -1), ()]", "[(-1, -2), -1]", "[(-2, -1), 0]",
    ]  # fmt: skip
    if not loop:
        # Other axes would not have diagonal matrices.
        axes += ["[(0, 1), (0, 1)]", "[(0, 1), 0]", "[(1, 0), (0, 1), (1, 0)]"]
    text = f"np.{name}({inputs}" + v.keywords(
        rng,
        signature=(0.3, signature_argument(rng, name)),
        axes=(0.1, rng.choice(axes)),
        casting=(0.05, casting_argument(rng)),
        order=(0.05, order_argument(rng)),
    )
    if rng.random() < 0.3:
        mode = rng.choice(["raise", "ignore", "call", "warn"])
        return f"with np.errstate(invalid={mode!r}, call=print):\n    x = {text})  # ulps: 1"
    return f"{text})  # ulps: 1"


# Ufuncs of NumPy's tests -----------------------------------------------------

RATIONAL = {
    1: """
        negative absolute floor ceil trunc rint square reciprocal sign isfinite positive
        _core._rational_tests.numerator _core._rational_tests.denominator
    """.split(),
    2: """
        add subtract multiply divide floor_divide remainder minimum maximum equal not_equal less
        less_equal greater greater_equal power logical_and _core._rational_tests.test_add
        _core._rational_tests.test_add_rationals _core._rational_tests.gcd
    """.split(),
}


def rational(rng):
    """Calls and methods with rational numbers, together with integers and other numbers."""

    def operand(shape):
        if rng.random() < 0.7:
            return v.rationals(rng, shape)
        others = [*v.INTEGERS, *v.INTEGERS, "f8", "f4", "O", "?"]
        return rng.choice(
            [v.any_array(rng, rng.choice(others), shape), "rational(1, 2)", "2", "1.5"]
        )

    shape = v.shape(rng)
    chosen = rng.random()
    if chosen < 0.2:
        operator = rng.choice(["+", "-", "*", "/", "//", "%", "==", "<", ">=", "**"])
        return f"({operand(shape)}) {operator} ({operand(v.broadcastable(rng, shape))})"
    if chosen < 0.45:
        name = rng.choice(
            ["add", "add", "multiply", "minimum", "maximum", "subtract", "divide", "equal"]
        )
        array = v.rationals(rng, shape)
        axis = v.axis(rng, len(shape))
        method = rng.choice(["reduce", "reduce", "accumulate", "reduceat", "outer", "at"])
        if method == "reduce":
            initial = rng.choice(["rational(1, 2)", "0", "1.5", "None"])
            named = v.keywords(
                rng, axis=(0.8, axis), keepdims=(0.2, "True"), initial=(0.3, initial)
            )
            return f"np.{name}.reduce({array}{named})"
        if method == "accumulate":
            return f"np.{name}.accumulate({array}, {axis})"
        if method == "outer":
            return f"np.{name}.outer({array}, {operand(v.shape(rng, 1))})"
        indices = [rng.randint(0, 3) for _ in range(rng.randint(0, 3))]
        if method == "reduceat":
            return f"np.{name}.reduceat({array}, {indices})"
        array = v.rationals(rng, shape, writeable=True)
        other = operand(v.broadcastable(rng, (len(indices),)))
        return f"a = {array}\nnp.{name}.at(a, {indices}, {other})"
    nin = rng.choice([1, 2, 2])
    inputs = [operand(v.broadcastable(rng, shape)) for _ in range(nin)]
    named, before = {}, ""
    if rng.random() < 0.15:
        out = v.rationals(rng, shape, writeable=True)
        if rng.random() < 0.4:
            out = v.any_array(rng, rng.choice(["O", "f8", "i8", "?"]), shape)
        before = f"out = {out}\n"
        named |= v.chosen(rng, out=(1.0, "out"), where=(0.2, where_argument(rng, shape)))
    named |= v.chosen(
        rng,
        dtype=(0.1, rng.choice(["rational", "'f8'", "object", "'i8'"])),
        casting=(0.1, casting_argument(rng)),
    )
    return f"{before}np.{rng.choice(RATIONAL[nin])}({', '.join(inputs)}{v.shuffled(rng, named)})"


# The core dimensions of all operands. The size `p` follows from the others.
EXTENSIONS = {
    "inner1d": ["i", "i", ""],
    "innerwt": ["i", "i", "i", ""],
    "cumsum": ["i", "i"],
    "cross1d": ["3", "3", "3"],
    "euclidean_pdist": ["nd", "p"],
    "conv1d_full": ["m", "n", "p"],
    "matmul": ["mn", "nk", "mk"],
    "matrix_multiply": ["mn", "nk", "mk"],
    "always_error": ["", "", ""],
    "always_error_unary": ["", ""],
    "always_error_gufunc": ["i", "", ""],
}


def extensions(rng):
    """Ufuncs with fixed, optional, missing and calculated core dimensions, and ones that fail."""
    fails = rng.random() < 0.08
    name = rng.choice([name for name in EXTENSIONS if ("error" in name) == fails])
    sizes = {letter: rng.choice([0, 1, 2, 2, 3, 3, 4]) for letter in "imndk"}
    sizes["3"] = rng.choice([3] * 9 + [2, 1])
    n = sizes["n"]
    is_distance = name == "euclidean_pdist"
    sizes["p"] = n * (n - 1) // 2 if is_distance else max(sizes["m"] + n - 1, 0)
    # The distances need an output. NumPy does not check its size.
    if not is_distance and rng.random() < 0.05:
        sizes["p"] += 1
    loop = v.shape(rng, rng.choice([0, 0, 1, 2]), 3)
    *inputs, result = EXTENSIONS[name]
    has_axes = any(inputs) and rng.random() < 0.25
    shapes, axes = [], []
    for letters in inputs:
        core = [sizes[letter] for letter in letters]
        if core and not is_distance and rng.random() < 0.03:
            core[0] += 1
        shape, entry = with_core(rng, v.broadcastable(rng, loop), core, has_axes)
        shapes.append(shape)
        axes.append(entry)
    shape, entry = with_core(rng, loop, [sizes[letter] for letter in result], has_axes)
    axes.append(entry)
    dtype = rng.choice(
        ["c16", "O"] if rng.random() < 0.05 else [*v.INTEGERS, "f2", "f4", "f8", "f8"]
    )
    named, before = {"axes": str(axes)} if has_axes else {}, ""
    # Results of a calculation that fails would come from memory that is not initialised.
    if not fails and rng.random() < (0.9 if is_distance else 0.25):
        out_dtype = rng.choice(["f8", "f8", "f8", "i8", "f4", "c16", "O"])
        before = f"out = {v.any_array(rng, out_dtype, shape, writeable=True)}\n"
        named["out"] = "out"
    named |= v.chosen(
        rng,
        axis=(0.03, rng.choice(["0", "-1", "1", "None"])),
        keepdims=(0.05, "True"),
        dtype=(0.05, rng.choice(["'f8'", "float", "'f4'", dtype_argument(rng)])),
        casting=(0.05, casting_argument(rng)),
        order=(0.05, order_argument(rng)),
        where=(0.01, "True"),
    )
    arrays = ", ".join(v.exact(rng, dtype, shape) for shape in shapes)
    function = f"np._core._umath_tests.{name}"
    if rng.random() < 0.03:
        method = rng.choice(["reduce", "accumulate", "reduceat", "at", "outer"])
        return f"{function}.{method}({arrays}{', [0]' if method == 'reduceat' else ''})"
    return f"{before}{function}({arrays}{v.shuffled(rng, named)})  # ulps: 1"


# Settings --------------------------------------------------------------------

# Calculations with errors, by the name of the setting for them.
ERRORS = {
    "divide": [
        "np.array([1.0, 2.0]) / 0", "np.divide(1, 0)", "np.log(0.0)", "np.log([0, 1])",
        "np.float32(1) / np.float32(0)", "np.array([5]) // 0", "np.int8(5) % np.int8(0)",
        "np.reciprocal(np.array([0.0]))", "np.array([3], 'm8[s]') / np.array([0], 'm8[s]')",
        "np.float_power(0, -1)", "np.arctanh(1.0)", "np.divide.reduce([1.0, 0.0, 2.0])",
        "np.divide.accumulate([1.0, 0.0])", "np.divide.at(np.ones(2), [0], 0)",
    ],
    "over": [
        "np.array([1e300]) * 1e300", "np.float32(1e38) * np.float32(10)", "np.exp(1000.0)",
        "np.int8(127) + np.int8(1)", "np.array([1e39]).astype('f4')", "-np.int8(-128)",
        "np.float16(1e4) * np.float16(1e4)", "np.power(np.float32(10), 50)", "np.cosh(1e3)",
        "np.multiply.reduce([1e200, 1e200])", "np.add(np.float32([3e38]), np.float32([3e38]))",
        "np.int64(2**62) * np.int64(4)", "np.array([1e39, 1.0], dtype='f8').sum(dtype='f4')",
    ],
    "under": [
        "np.array([1e-300]) * 1e-300", "np.exp(-1000.0)", "np.float32(1e-38) * np.float32(1e-10)",
        "np.array([1e-300]).astype('f4')", "np.float16(1e-7) / np.float16(3)",
        "np.multiply.reduce([1e-200, 1e-200])",
    ],
    "invalid": [
        "np.sqrt(-1.0)", "np.array([np.inf]) - np.inf", "np.log(-1.0)", "np.float64(0) / 0",
        "np.array([np.nan]).astype('i4')", "np.arccos([2.0])", "np.float64(np.inf) % 2",
        "np.array([0.0, 1.0]) / 0", "np.subtract.reduce([np.inf, np.inf])", "np.fmod(1.0, 0)",
        "np.add.accumulate([np.inf, -np.inf])", "np.array([300.5]).astype('u1')",
        "np.sqrt(np.array([1.0, -1.0, 4.0]))", "np.array(1e300).astype('i8')",
    ],
}  # fmt: skip
MODES = ["ignore", "warn", "raise", "call", "print", "log"]
# Definitions of a handler, and the modes that make use of it.
HANDLERS = {
    "def f(kind, flags): print(kind, flags)": "call",
    "class f:\n    def write(message): print('written:', message)": "log",
    "def f(kind, flags): raise ValueError(kind)": "call",
    "class f:\n    write = 1": "log",
}


def settings(rng):
    """Errors of floating point numbers, and all ways to say what should happen then."""
    chosen = rng.choice([modes_with, modes_with, modes_with, modes_set, modes_around, buffer_size])
    return chosen(rng)


def handler(rng):
    """The definition of a handler `f`, and the mode for it."""
    working = list(HANDLERS.items())[:2]
    return rng.choice(working if rng.random() < 0.85 else list(HANDLERS.items()))


def modes(rng, probability, *usable):
    """Arguments of ``errstate`` and ``seterr``. Some modes need a handler."""
    names = ["all", "divide", "over", "under", "invalid"]
    usual = ["ignore", "warn", "warn", "print", *usable * 2]
    named = {
        name: repr(v.mostly(rng, usual, MODES, 0.15))
        for name in names
        if rng.random() < probability
    }
    if rng.random() < 0.03:
        named[rng.choice([*names, "spam"])] = rng.choice(["'spam'", "None", "1", "b'warn'"])
    return named


def calculations(rng, indent=""):
    lines = [rng.choice(ERRORS[rng.choice(list(ERRORS))]) for _ in range(rng.randint(1, 3))]
    return "".join(f"{indent}x{i} = {line}\n" for i, line in enumerate(lines))


def modes_with(rng):
    """``with np.errstate(...)``, often with a handler."""
    if rng.random() < 0.7:
        definition, mode = handler(rng)
        before = f"{definition}\n"
        named = modes(rng, 0.6, mode) | {"call": "f"}
    else:
        before, named = "", modes(rng, 0.6)
        named |= v.chosen(rng, call=(0.3, rng.choice(["None", "print", "3", "len"])))
    arguments = v.shuffled(rng, named).removeprefix(", ")
    body = calculations(rng, "    ")
    return f"{before}with np.errstate({arguments}):\n{body}np.geterr(), np.geterrcall()"


def modes_set(rng):
    """``seterr`` and ``seterrcall``."""
    before, usable = "", []
    if rng.random() < 0.6:
        definition, mode = handler(rng)
        before, usable = f"{definition}\nnp.seterrcall(f)\n", [mode]
    elif rng.random() < 0.5:
        function = v.mostly(rng, ["None", "print"], ["3", "object()"])
        before, usable = f"before = np.seterrcall({function})\n", ["call"] * (function == "print")
    arguments = v.shuffled(rng, modes(rng, 0.4, *usable)).removeprefix(", ")
    return f"{before}old = np.seterr({arguments})\n{calculations(rng)}old, np.geterr(), np.geterrcall()"


def modes_around(rng):
    """``errstate`` as a decorator, and inside of another one."""
    first, second = (v.shuffled(rng, modes(rng, 0.4)).removeprefix(", ") for _ in range(2))
    if rng.random() < 0.5:
        return (
            f"@np.errstate({first})\ndef g(x):\n    return x / 0, np.geterr()\n"
            "g(np.float64(1)), g(np.ones(2)), np.geterr()"
        )
    inside = "e" if rng.random() < 0.15 else f"np.errstate({second})"
    return (
        f"e = np.errstate({first})\nwith e:\n    x = np.geterr()\n"
        f"    with {inside}:\n        y = np.geterr()\n    z = np.geterr()"
    )


def buffer_size(rng):
    """``setbufsize``, which shows in the warnings of calculations with casts."""
    size = rng.choice([16, 16, 32, 64, 8192, 16 * 625000])
    if rng.random() < 0.15:
        size = rng.choice([0, -16, 5, 17, 10**8, None, 16.0, "a"])
    n = rng.choice([15, 16, 17, 40, 100])
    big = rng.choice(["1e39", "1", "np.nan", "3e38"])
    return (
        f"old = np.setbufsize({size!r})\n"
        f"x = np.arange({n}, dtype='i2') + np.full({n}, {big}).astype('>f4')\n"
        f"y = np.add.reduce(np.full((3, {n}), {big}), axis={rng.choice([0, 1])}, dtype='f4')\n"
        "old, np.getbufsize(), np.geterr()"
    )


CIRCUMSTANCES = [
    "np.setbufsize(16)",
    "np.setbufsize(48)",
    "np.seterr(all='warn')",
    "np.seterr(all='ignore')",
    "np.seterr(all='raise')",
    "__import__('warnings').simplefilter('error')",
]


def circumstances(rng):
    """Code of other sorts, with small buffers, or with warnings or errors as exceptions."""
    families = [family for family in FAMILIES if family not in [settings, circumstances]]
    weights = [FAMILIES[family] for family in families]
    code = rng.choices(families, weights)[0](rng)
    before = rng.sample(CIRCUMSTANCES, rng.choice([1, 1, 1, 2]))
    return "\n".join([*before, code])


# Functions of Python as ufuncs -----------------------------------------------

FUNCTIONS = {
    0: ["lambda: 1", "list"],
    1: [
        "str", "int", "abs", "lambda x: x", "lambda x: None", "lambda x: (x, 1)", "lambda x: 1 / x",
        "repr", "np.sin", "len",
    ],
    2: [
        "lambda x, y: x + y", "lambda x, y: x + y", "max", "lambda x, y: (x, y)", "divmod",
        "lambda x, y: [x]", "lambda *a: len(a)", "lambda x, y: isinstance(x, type(y))", "np.add",
    ],
    3: ["lambda *a: a", "lambda x, y, z: x", "max", "lambda *a, b=1: a[0]"],
}  # fmt: skip


def from_python(rng):
    """``frompyfunc``, whose results have everything that other ufuncs have."""
    nin, nout = rng.choice([1, 1, 2, 2, 2, 2, 3]), rng.choice([0, 1, 1, 1, 1, 1, 2, 2, 3])
    if rng.random() < 0.05:
        # NumPy crashes without any operands.
        nin, nout = 0, 1
    function = rng.choice(FUNCTIONS[nin])
    counts = rng.choice([f"{nin}, {nout}", f"nin={nin}, nout={nout}"])
    if rng.random() < 0.02:
        function = rng.choice(["None", "3", "'a'"])
    if rng.random() < 0.02:
        counts = rng.choice(["1", "'a', 1", "40, 30", "1.0, 1", "1, 1, 1"])
    identity = rng.choice(["0", "None", "''", "[]", "1.5", "()"])
    before = (
        f"f = np.frompyfunc({function}, {counts}{v.keywords(rng, identity=(0.35, identity))})\n"
    )
    kind = rng.choice([NUMBERS, OBJECTS, OBJECTS, TEXT, TIMES])
    if function == "len":
        kind = TEXT
    shape = v.shape(rng, largest=3)
    if rng.random() < 0.1:
        names = "types ntypes nin nout nargs identity signature __name__ __doc__".split()
        return f"{before}f, {', '.join(f'f.{name}' for name in names)}"
    if nin == 2 and nout == 1 and rng.random() < 0.6:
        after = method_of(rng, kind, shape)
        if "f.at" in after:
            # Ufuncs would fail because of the exceptions of earlier elements.
            before = before.replace("(np.add,", "(divmod,")
        return before + after
    inputs = some_operands(rng, kind, shape, nin)
    named = v.chosen(
        rng,
        dtype=(0.05, dtype_argument(rng)),
        casting=(0.05, casting_argument(rng)),
        subok=(0.05, "False"),
    )
    if nout == 1 and rng.random() < 0.2:
        before += f"out = {output(rng, 'O', shape)}\n"
        named["out"] = "out"
    arguments = (", ".join(inputs) + v.shuffled(rng, named)).removeprefix(", ")
    return f"{before}f({arguments})"


def some_operands(rng, kind, shape, count):
    """Operands for a function of Python. Usually it can combine them."""
    dtypes = rng.choices(kind.dtypes, k=count)
    if rng.random() < 0.8:
        dtypes = dtypes[:1] * count
    return [operand(rng, dtype, v.broadcastable(rng, shape)) for dtype in dtypes]


def method_of(rng, kind, shape):
    """A method of the ufunc `f`, which has two inputs."""
    a, b = some_operands(rng, kind, shape, 2)
    method = rng.choice(["reduce", "reduce", "accumulate", "outer", "reduceat", "at"])
    if method == "outer":
        return f"f.outer({a}, {b})"
    if method == "at":
        chosen = index(rng, shape)[0] if shape else "()"
        a = v.any_array(rng, rng.choice(kind.dtypes), shape, writeable=True)
        return f"a = {a}\nf.at(a, {chosen}, {b})"
    named = {"axis": v.axis(rng, len(shape))}
    named |= v.chosen(rng, dtype=(0.1, dtype_argument(rng)))
    if method == "reduce":
        named |= v.chosen(rng, initial=(0.3, v.number(rng)), keepdims=(0.2, "True"))
    return f"f.{method}({a}{', [0]' if method == 'reduceat' else ''}{v.shuffled(rng, named)})"


VECTORIZABLE = {
    1: [
        "lambda x: x + 1", "lambda x, y=2: x * y", "lambda x: (x, -x)", "lambda *a: len(a)",
        "lambda x, *, k=1: x * k", "str", "lambda x: str(x)", "lambda x: None", "abs",
        "lambda x: x == 1",
    ],
    2: ["lambda x, y: x + y", "lambda x, y=2: x * y", "max", "lambda *a: a"],
}  # fmt: skip
CORES = ["'()->()'", "'(n)->()'", "'(n)->(n)'", "'(m,n)->(n)'", "'(n)->(),(n)'", "'(n)->(m)'"]


def vectorized(rng):
    """``np.vectorize``, also as a decorator."""
    kind = rng.choice([NUMBERS, NUMBERS, NUMBERS, OBJECTS, TIMES, TEXT])
    nin = rng.choice([1, 1, 2])
    function = rng.choice(VECTORIZABLE[nin])
    shape = v.shape(rng, largest=3)
    otypes = ["'d'", "['f4']", "[object]", "'O'", "'O'", "[object]", "'D'", "'S'", "['U5']", "'?'"]
    odd_otypes = ["'dd'", "[float, int]", "''", "1", "'spam'", "[None]"]
    if "(x, -x)" in function:
        otypes, odd_otypes = odd_otypes[:2], otypes
    named = v.chosen(
        rng,
        otypes=(0.5 if 0 in shape else 0.3, v.mostly(rng, otypes, odd_otypes)),
        excluded=(0.1, rng.choice(["{0}", "{1}", "['y']", "{'x'}", "{0, 'k'}"])),
        cache=(0.15, "True"),
        doc=(0.05, "'text'"),
    )
    if rng.random() < 0.15:
        functions = {
            1: ["np.sum", "np.sort", "lambda x: x[0]", "lambda x: x"],
            2: ["np.add", "np.append", "lambda x, y: len(x) + y[0]"],
        }
        function = rng.choice(functions[nin])
        cores = (
            CORES
            if nin == 1
            else ["'(n),(n)->(n)'", "'(n),(n)->(m)'", "'(n),(n)->()'", "'(),()->()'"]
        )
        named["signature"] = v.mostly(rng, cores, ["'n->'", "'(n)'", "''", "None", "1"])
        shape = (*shape, rng.randint(1, 3)) if len(shape) < 2 else shape
    inputs = some_operands(rng, kind, shape, nin)
    if rng.random() < 0.03:
        inputs = rng.choice([[], inputs * 2, [f"x={inputs[0]}"]])
    elif "k=" in function and rng.random() < 0.5:
        inputs.append(f"k={v.number(rng)}")
    if rng.random() < 0.05:
        return (
            "@np.vectorize\ndef f(x):\n    'text'\n    return x + 1\n"
            f"f({inputs[0] if inputs else ''}), f.__doc__, f.__name__"
        )
    before = f"f = np.vectorize({function}{v.shuffled(rng, named)})\n"
    if rng.random() < 0.1:
        names = "__doc__ __name__ otypes signature excluded cache pyfunc".split()
        return f"{before}{', '.join(f'f.{name}' for name in names)}"
    return f"{before}f({', '.join(inputs)})"


# Attributes ------------------------------------------------------------------

NAMES = [name for name, value in vars(numpy._core.umath).items() if isinstance(value, numpy.ufunc)]
METHODS = ["reduce", "accumulate", "reduceat", "outer", "at", "resolve_dtypes"]


def attributes(rng):
    """What ufuncs say about themselves, and what one can do with them as objects."""
    name = rng.choice(["spam", "__name__", "nin", "types", "identity", "__doc__", "reduce"])
    question = rng.choice(
        [
            "f, str(f), hash(f) == hash(f), f == f, bool(f), callable(f)",
            "f.nin, f.nout, f.nargs, f.ntypes, f.types, f.identity, f.signature",
            "f.__name__, f.__module__, f.__doc__, f.__dict__",
            "f.__qualname__",
            "f.__signature__",
            "dir(f), type(f)",
            "import inspect\ninspect.signature(f)",
            "import pickle\npickle.loads(pickle.dumps(f)) is f",
            f"import pickle\npickle.dumps(f, {rng.randint(0, 3)})",
            "import copy\ncopy.copy(f) is f, copy.deepcopy(f) is f",
            f"f.{name} = 'x'\nf.{name}, f.__dict__",
            f"del f.{name}",
            f"f.{rng.choice(METHODS)}.__doc__",
            f"f.{rng.choice(METHODS)}()",
            f"f.{rng.choice(METHODS)}(1, 2, 3, spam=4)",
            "f._loops",
        ]
    )
    return f"f = np._core.umath.{rng.choice(NAMES)}\n{question}"


FAMILIES = {
    call: 30,
    numeric: 8,
    overlap: 8,
    reduction: 16,
    at: 7,
    outer: 3,
    resolve_dtypes: 3,
    generalized: 7,
    linalg: 1,
    rational: 2,
    extensions: 2,
    settings: 4,
    circumstances: 12,
    from_python: 3,
    vectorized: 2,
    attributes: 1,
    operators.case: 14,
    scalars.case: 12,
    overrides.case: 5,
}


def case(rng):
    # Vector loops and scalar ones round some functions differently, but both packages
    # have to choose the same.
    return rng.choices(list(FAMILIES), list(FAMILIES.values()))[0](rng)
