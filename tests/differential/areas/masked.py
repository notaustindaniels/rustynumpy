"""Masked arrays: `numpy.ma.core`, `numpy.ma.extras` and `numpy.ma.mrecords`.

All of it is written in Python, and the port uses the same files. What can differ is what
they are built on, so the code here takes many paths through them. Most pieces of code make
a masked array `m`, do something with it, and leave it in a variable: the data below the
mask, the mask, the fill value, and whether the mask is hard or shared are all compared.

`case` chooses between creation, arithmetic, comparisons, reductions, indexing, changes of
the mask, shapes, sorting and sets, printing, copies and pickles, and records. Functions of
`np` that know nothing of masks are called with masked arrays as well.
"""

import values as v

NUMBERS = ["i8", "i8", "i4", "f8", "f8", "f8", "f4", "u1", "c16", "f2", ">f8", "?", "i2"]
OTHERS = ["O", "S3", "U2", "M8[D]", "m8[s]", "V4"]
STRUCTS = v.STRUCTS

UNARY = """abs absolute angle arccos arccosh arcsin arcsinh arctan arctanh around ceil conjugate cos cosh exp fabs floor
    log log10 log2 logical_not negative sin sinh sqrt tan tanh""".split()
BINARY = """add arctan2 bitwise_and bitwise_or bitwise_xor divide equal floor_divide fmod greater greater_equal hypot
    less less_equal logical_and logical_or logical_xor mod multiply not_equal remainder subtract true_divide""".split()
OPERATORS = ["+", "-", "*", "/", "//", "%", "**", "&", "|", "^", "<<", ">>", "@"]
COMPARISONS = ["==", "!=", "<", "<=", ">", ">="]


# Building blocks -------------------------------------------------------------


def any_dtype(rng):
    """Text like `i4`, or a list of fields."""
    return v.mostly(rng, NUMBERS, OTHERS + STRUCTS, 0.2)


def flag(rng, dtype):
    """The value of an element of the mask of a dtype."""
    if isinstance(dtype, str) and "," in dtype:
        dtype = [("", part) for part in dtype.split(",")]
    if isinstance(dtype, list):
        parts = [v.nested(rng, field[2], lambda: rng.choice("001")) if len(field) > 2 else flag(rng, field[1]) for field in dtype]
        return f"({', '.join(parts)},)"
    return rng.choice("0001")


def mask(rng, shape, dtype="i8"):
    """The value of a `mask` argument for data of some shape and dtype."""
    chosen = rng.random()
    if chosen < 0.12:
        return rng.choice(["True", "False", "np.ma.nomask", "None", "1", "0"])
    if chosen < 0.15:
        return rng.choice(["[1]", "[1, 0]", "[[1, 0], [0, 1]]", "np.zeros((3, 1), bool)", "'a'", "[0.5, 0]", "np.ma.masked", "[]"])
    plain = isinstance(dtype, str) and "," not in dtype
    text = v.nested(rng, shape, lambda: flag(rng, dtype if chosen > 0.2 else "?"))
    if rng.random() < 0.5 or 0 in shape:
        return text
    return v.laid_out(rng, f"np.array({text}, dtype={'bool' if plain else f'np.ma.make_mask_descr({dtype!r})'})", shape, 0.4)


def fill_value(rng, dtype):
    """A fill value for a dtype, sometimes one that does not fit."""
    if rng.random() < 0.15:
        return rng.choice(["None", "'N/A'", "1e20", "999999", "np.nan", "-1", "[1, 2]", "b'?'", "1j", "300", "np.ma.masked", "(1, 2)", "2**70"])
    if isinstance(dtype, list) or "," in dtype:
        return rng.choice(["(1, 2)", "7", "(0, 0.5)", "np.zeros((), 'i4,f8')[()]", "((1, 2), 3.5)", "((1, b'a'), True)"])
    return v.element(rng, dtype)


def options(rng, shape, dtype):
    """Arguments for the constructor."""
    return v.keywords(
        rng,
        mask=(0.88, mask(rng, shape, dtype)),
        fill_value=(0.2, fill_value(rng, dtype)),
        hard_mask=(0.15, rng.choice(["True", "True", "False"])),
        shrink=(0.05, "False"),
        copy=(0.1, "True"),
    )


def masked(rng, dtype=None, shape=None, layout=0.3):
    """A masked array."""
    dtype = any_dtype(rng) if dtype is None else dtype
    shape = v.shape(rng, rng.choice([0, 1, 1, 1, 2, 2, 3]), 4) if shape is None else shape
    if rng.random() < 0.02:
        return "np.ma.masked"
    data = v.array(rng, dtype, shape, layout)
    if len(shape) == 2 and rng.random() < 0.04:
        # `*` is the matrix product.
        data = f"np.asmatrix({exact(rng, dtype if dtype in NUMBERS else 'i4', shape)})"
    elif rng.random() < 0.05:
        # It remembers what the array below the mask was made from.
        data = f"{data}.view(Subclass)"
    text = f"np.ma.array({data}{options(rng, shape, dtype)})"
    if len(shape) and rng.random() < 0.1:
        # A view shares the mask.
        text += rng.choice(["[:]", "[::-1]", "[...]", ".view()", ".T", ".copy()"])
    return text


def operand(rng, shape):
    """Something to combine with a masked array of a shape."""
    chosen = rng.random()
    if chosen < 0.35:
        return v.number(rng)
    if chosen < 0.4:
        return rng.choice(["np.ma.masked", "None", "'a'", "[1, 2]", "np.ma.nomask", "()", "np.array(None)", "object()", "0", "0.0"])
    shape = v.broadcastable(rng, shape)
    if chosen < 0.5:
        return v.array(rng, rng.choice(NUMBERS), shape)
    return masked(rng, rng.choice(NUMBERS), shape)


def output(rng, shape, dtypes=("f8", "f8", "i8", "c16", "?", "f4")):
    """The value of an `out` argument for a result of a shape.

    Arrays of objects are left out, because NumPy crashes if a reduction of other numbers has
    to write there.
    """
    dtype = rng.choice(dtypes)
    return rng.choice([f"np.zeros({shape}, {dtype!r})", f"np.ma.zeros({shape}, {dtype!r})", f"np.ma.array(np.ones({shape}, {dtype!r}), mask=True)"])


def where(rng, shape, probability):
    """The argument `where` of a ufunc, with an output, because the rest would be random."""
    return f", where={mask(rng, shape)}, out={output(rng, shape)}" if rng.random() < probability else ""


def exponent(rng, shape):
    """Not too large, because powers of Python integers have all their digits."""
    if rng.random() < 0.5:
        return rng.choice(["2", "-1", "0.5", "0", "3", "-2.5", "np.ma.masked", "np.int8(2)", "2j", "np.nan", "None"])
    return masked(rng, rng.choice(["i1", "f8", "u1", "f4", "?", "c16"]), v.broadcastable(rng, shape))


def exact(rng, dtype, shape):
    """An array of numbers whose sums and products are exact, in every order.

    There are no complex ones: with zeros for masked elements, the signs of zeros in the
    products would depend on the order.
    """
    dtype = dtype.replace("c16", "f8")
    data = v.nested(rng, shape, lambda: str(rng.randint(-9, 9) / 2 if "f" in dtype else rng.randint(0, 9)))
    return v.laid_out(rng, f"np.array({data}, dtype={dtype!r}).reshape({shape})", shape, 0.4)


def masked_exact(rng, dtype, shape):
    return f"np.ma.array({exact(rng, dtype, shape)}{options(rng, shape, dtype)})"


def small_shape(rng, *dimensions):
    return v.shape(rng, rng.choice(dimensions or (0, 1, 1, 2, 2, 3)), 4)


def reduced(shape, axis):
    """The shape after a reduction, if the axis is right."""
    if axis == "None":
        return ()
    axes = [int(a) for a in axis.strip("(),").split(",") if a.strip()]
    kept = {a % len(shape) for a in axes if shape and -len(shape) <= a < len(shape)}
    return tuple(n for i, n in enumerate(shape) if i not in kept)


# Creation --------------------------------------------------------------------


def creation(rng):
    shape = small_shape(rng)
    dtype = any_dtype(rng)
    data = v.array(rng, dtype, shape)
    other = v.dtype(rng, ["i8", "f8", "f4", "i2", "c16", "O", "S5", "U3", "?", "m8[s]", "i4,f8"])
    number = rng.choice(["0", "1", "2.5", "-1", "np.nan", "'a'", "np.ma.masked", "3", "[1, 2]", "None"])
    copy = rng.choice(["True", "False"])
    chosen = rng.random()
    if chosen < 0.35:
        name = rng.choice(["array", "array", "masked_array", "MaskedArray"])
        if rng.random() < 0.3:
            data = masked(rng, dtype, shape)
        elif rng.random() < 0.15:
            data = rng.choice(["[1, np.ma.masked, 3]", "[[1, 2], [np.ma.masked, 4]]", "[np.ma.array([1, 2], mask=[0, 1]), [3, 4]]", "None", "5",
                               "(1, 2.5)", "[1, 'a', None]", "[[1, 2], [3]]", "[]", "np.ma.masked", "range(3)", "{1: 2}", "'abc'"])
        extra = v.keywords(
            rng,
            dtype=(0.3, other),
            order=(0.15, rng.choice(["'C'", "'F'", "'K'", "'A'", "None", "'X'"])),
            keep_mask=(0.2, rng.choice(["False", "False", "True"])),
            subok=(0.1, "False"),
            ndmin=(0.15, rng.choice(["1", "2", "3", "0"])),
        )
        return f"np.ma.{name}({data}{extra}{options(rng, shape, dtype)})"
    if chosen < 0.5:
        name = rng.choice(["equal", "greater", "greater_equal", "less", "less_equal", "not_equal"])
        x = rng.choice([data, masked(rng, dtype, shape)])
        return rng.choice([
            f"np.ma.masked_{name}({x}, {number}{v.keywords(rng, copy=(0.3, copy))})",
            f"np.ma.masked_{rng.choice(['inside', 'outside'])}({x}, {number}, {v.number(rng)}{v.keywords(rng, copy=(0.3, copy))})",
            f"np.ma.masked_object({x}, {number}{v.keywords(rng, copy=(0.2, copy), shrink=(0.2, 'False'))})",
            f"np.ma.masked_values({x}, {number}{v.keywords(rng, copy=(0.2, copy), shrink=(0.2, 'False'), rtol=(0.2, '0.1'), atol=(0.2, '1'))})",
            f"a = {x}\nm = np.ma.masked_invalid(a{v.keywords(rng, copy=(0.4, copy))})",
            f"a = {x}\nm = np.ma.fix_invalid(a{v.keywords(rng, copy=(0.4, copy), mask=(0.3, mask(rng, shape)), fill_value=(0.3, '-1'))})",
            f"a = {x}\nm = np.ma.masked_where({mask(rng, shape)}, a{v.keywords(rng, copy=(0.5, copy))})",
        ])  # fmt: skip
    n = rng.choice(["0", "1", "3", "-1", "2.5"])
    extra = v.keywords(rng, fill_value=(0.2, fill_value(rng, "f8")), hardmask=(0.2, "True"))
    like = v.keywords(rng, dtype=(0.3, other), order=(0.1, "'F'"), subok=(0.1, "False"), shape=(0.15, "(2, 2)"))
    if chosen < 0.75:
        return rng.choice([
            f"np.ma.asarray({rng.choice([data, masked(rng)])}{v.keywords(rng, dtype=(0.3, other), order=(0.2, repr('F')))})",
            f"np.ma.asanyarray({rng.choice([data, masked(rng), f'np.asmatrix({data})'])}{v.keywords(rng, dtype=(0.3, other), order=(0.2, repr('F')))})",
            f"np.ma.arange({n}, {rng.choice(['5', '2.5', 'None'])}{extra}{v.keywords(rng, dtype=(0.3, other), step=(0.3, '2'))})",
            f"np.ma.{rng.choice(['zeros', 'ones'])}({shape}{extra}{v.keywords(rng, dtype=(0.5, other), order=(0.2, repr('F')))})",
            f"m = np.ma.empty({shape}{extra}{v.keywords(rng, dtype=(0.5, other))})\nr = m.fill_value, m.mask, m.dtype, m.shape\ndel m",
            f"np.ma.identity({n}{extra}{v.keywords(rng, dtype=(0.5, other))})",
            f"np.ma.indices({shape}{extra}{v.keywords(rng, dtype=(0.3, other))})",
            f"np.ma.fromfunction(lambda *i: sum(i) {rng.choice(['> 1', '+ 0.5', ''])}, {shape}{v.keywords(rng, dtype=(0.3, other))})",
            f"np.ma.frombuffer(b'abcdefgh' * 2{v.keywords(rng, dtype=(0.8, other), count=(0.3, n), offset=(0.3, '8'))})",
            f"np.ma.{rng.choice(['zeros_like', 'ones_like'])}({masked(rng)}{like})",
            f"m = np.ma.empty_like({masked(rng)}{like})\nr = m.fill_value, m.mask, m.dtype, m.shape\ndel m",
            f"repr(np.ma.masked_all({shape}{v.keywords(rng, dtype=(0.7, repr(dtype)))}))",
            f"m = np.ma.masked_all_like({masked(rng)})\nr = repr(m), m.fill_value, m.mask\ndel m",
            f"m = {masked(rng)}\nnp.ma.fromflex(m.toflex())",
            f"np.ma.fromflex({rng.choice([data, 'np.zeros(3, [(' + repr('_data') + ', float), (' + repr('_mask') + ', bool)])'])})",
        ])  # fmt: skip
    m = masked(rng, dtype, shape)
    return rng.choice([
        f"np.ma.make_mask({mask(rng, shape, dtype)}{v.keywords(rng, copy=(0.3, copy), shrink=(0.4, 'False'), dtype=(0.3, f'np.ma.make_mask_descr({dtype!r})'))})",
        f"np.ma.make_mask_none({shape}{v.keywords(rng, dtype=(0.7, repr(dtype)))})",
        f"np.ma.make_mask_descr({dtype!r})",
        f"np.ma.mask_or({mask(rng, shape, dtype)}, {mask(rng, shape, dtype)}{v.keywords(rng, copy=(0.3, copy), shrink=(0.4, 'False'))})",
        f"np.ma.mask_or(np.ma.getmaskarray({m}), np.ma.getmaskarray({masked(rng, dtype, shape)}))",
        f"np.ma.flatten_mask({mask(rng, shape, dtype)})",
        f"np.ma.flatten_structured_array({v.mostly(rng, [masked(rng, rng.choice(STRUCTS)), v.array(rng, rng.choice(STRUCTS), shape)], [m])})",
        f"m = {m}\nnp.ma.getmask(m), np.ma.getmaskarray(m), np.ma.getdata(m), np.ma.getdata(m, subok=False)",
        f"m = {m}\nnp.ma.is_mask(m), np.ma.is_mask(m.mask), np.ma.is_masked(m), np.ma.isMA(m), np.ma.isMaskedArray(m.data), np.ma.isarray(m)",
        f"m = {m}\n[np.ma.{rng.choice(['default_fill_value', 'maximum_fill_value', 'minimum_fill_value'])}(x) for x in (m, m.data, m.dtype)]",
        f"np.ma.{rng.choice(['default_fill_value', 'maximum_fill_value', 'minimum_fill_value'])}({rng.choice([number, 'np.dtype(' + other + ')', 'object()'])})",
        f"np.ma.common_fill_value({m}, {rng.choice([masked(rng, dtype), number])})",
        f"m = {m}\nnp.ma.set_fill_value(m, {fill_value(rng, dtype)})",
        f"m = {m}\nm.fill_value = {fill_value(rng, dtype)}\nr = m.filled(), m.get_fill_value()",
        f"np.ma.filled({rng.choice([m, data, number])}{v.keywords(rng, fill_value=(0.6, fill_value(rng, dtype)))})",
        f"m = {m}\nm.filled({fill_value(rng, dtype)})",
        f"np.ma.{rng.choice(['ndim', 'shape', 'size'])}({m})",
        f"np.ma.size({m}, {v.axis(rng, len(shape))})",
    ])  # fmt: skip


# Arithmetic ------------------------------------------------------------------


def arithmetic(rng):
    shape = small_shape(rng)
    m = masked(rng, rng.choice(NUMBERS) if rng.random() < 0.9 else None, shape)
    other = operand(rng, shape)
    if rng.random() < 0.2:
        m, other = other, m
    lines = f"m = {m}\nn = {other}\n"
    axis = v.axis(rng, len(shape), several=0.05)
    chosen = rng.random()
    if chosen < 0.2:
        extra = v.keywords(rng, out=(0.06, output(rng, shape)), dtype=(0.04, "float")) or where(rng, shape, 0.05)
        if (name := rng.choice(UNARY)) == "around":
            extra = f", {rng.choice(['0', '1', '-1', '2'])}{extra}"
        return f"m = {m}\nr = np.ma.{name}(m{extra})"
    if chosen < 0.4:
        if rng.random() < 0.1:
            third = f", {rng.choice(['None', '3', 'np.ma.masked'])}" if rng.random() < 0.2 else ""
            return f"m = {m}\nn = {exponent(rng, shape)}\nr = np.ma.power(m, n{third})"
        name = v.mostly(rng, BINARY, ["left_shift", "right_shift", "maximum", "minimum"], 0.2)
        extra = v.keywords(rng, out=(0.05, output(rng, shape)), dtype=(0.04, "float")) or where(rng, shape, 0.04)
        return f"{lines}r = np.ma.{name}(m, n{extra if name in BINARY else ''})"
    if chosen < 0.5:
        name = rng.choice(["add", "multiply", "bitwise_or", "logical_and", "subtract", "equal", "hypot", "maximum", "minimum"])
        extra = v.keywords(rng, dtype=(0.15, "float")) if name not in ("maximum", "minimum") else ""
        return rng.choice([
            f"{lines}r = np.ma.{name}.outer(m, n)",
            f"m = {m}\nr = np.ma.{name}.reduce(m, {axis}{extra})",
            f"m = {m}\nr = np.ma.{name}.reduce(m{extra})",
            f"m = {m}\nr = np.ma.{rng.choice(['add', 'multiply', 'logical_or'])}.accumulate(m, {axis})",
            f"m = {m}\nr = np.ma.{rng.choice(['alltrue', 'sometrue'])}(m, {axis})",
        ])  # fmt: skip
    if chosen < 0.75:
        operator = rng.choice(OPERATORS)
        if operator == "**":
            lines = f"m = {m}\nn = {exponent(rng, shape)}\n"
        elif operator == "@":
            shapes = rng.choice([((2, 3), (3, 2)), ((3,), (3,)), ((2, 2), (2,)), ((2,), (3,)), ((), (2,))])
            lines = "".join(f"{name} = {masked_exact(rng, rng.choice(NUMBERS), shape)}\n" for name, shape in zip("mn", shapes))
        return f"{lines}r = m {operator} n" if chosen < 0.65 else f"{lines}k = m\nm {operator}= n"
    if chosen < 0.85:
        return f"{lines}r = m {rng.choice(COMPARISONS)} n"
    if chosen < 0.88:
        return f"m = {m}\nr = {rng.choice(['-m', '+m', '~m', 'abs(m)', 'divmod(m, 2)', 'divmod(7, m)', 'bool(m)', 'float(m)', 'int(m)', 'complex(m)', 'len(m)', 'm.__index__()', 'm.real, m.imag', 'm.conj()', 'round(m)', '3 in m', 'np.ma.masked in m', 'm in m', 'hash(np.ma.array(m))'])}"
    # The functions of numpy itself.
    one, two = (where(rng, shape, 0.1) for _ in range(2))
    return rng.choice([
        f"m = {m}\nr = np.{rng.choice(['sqrt', 'log', 'arccos', 'exp', 'negative', 'isnan', 'sign', 'logical_not', 'arctanh', 'square'])}(m{one})",
        f"m = {m}\nr = np.{rng.choice(['modf', 'frexp', 'divmod'])}(m)".replace("divmod(m)", "divmod(m, 3)"),
        f"{lines}r = np.{rng.choice(['add', 'divide', 'floor_divide', 'maximum', 'equal', 'arctan2', 'logical_or'])}(m, n{two})",
        f"m = {m}\nn = {exponent(rng, shape)}\nr = np.power(m, n)",
        f"{lines}r = np.{rng.choice(['add', 'multiply', 'true_divide'])}(m, n, out={output(rng, shape)})",
        f"m = {m}\nr = np.{rng.choice(['add', 'multiply', 'maximum'])}.{rng.choice(['reduce', 'accumulate'])}(m, axis={axis})",
        f"{lines}r = np.{rng.choice(['add', 'subtract'])}.outer(m, n)",
        f"m = {m}\nnp.add.at(m, 0, 1)",
        f"m = {m}\nr = np.ma.is_masked(m), str(np.ma.{rng.choice(['add', 'sqrt', 'divide', 'log'])})",
    ])  # fmt: skip


def functions(rng):
    """Functions of two or more arrays."""
    shape = small_shape(rng, 1, 1, 2, 2)
    dtype = rng.choice(NUMBERS)
    m, n = masked(rng, dtype, shape), masked(rng, None if rng.random() < 0.05 else rng.choice(NUMBERS), v.broadcastable(rng, shape))
    lines = f"m = {m}\nn = {n}\n"
    vector = f"m = {masked_exact(rng, dtype, (rng.randint(1, 6),))}\nn = {masked_exact(rng, rng.choice(NUMBERS), (rng.randint(1, 4),))}\n"
    square = [masked_exact(rng, dtype, (3, 2)), masked_exact(rng, rng.choice(NUMBERS), (2, 3)), masked_exact(rng, dtype, (2,)), masked_exact(rng, dtype, (3,)), "np.ma.masked"]
    propagate = v.keywords(rng, mode=(0.4, rng.choice(["'full'", "'same'", "'valid'", "'x'"])), propagate_mask=(0.5, "False"))
    return rng.choice([
        f"{lines}np.ma.allclose(m, n{v.keywords(rng, masked_equal=(0.4, 'False'), rtol=(0.3, '1'), atol=(0.3, '2'))})",
        f"{lines}np.ma.allequal(m, n{v.keywords(rng, fill_value=(0.4, 'False'))})",
        f"{lines}np.ma.where({mask(rng, shape)}, m, n)",
        f"{lines}np.ma.where(m > 0, m, {rng.choice(['np.ma.masked', 'n', '0', 'np.nan'])})",
        f"m = {m}\nnp.ma.where(m)",
        f"{lines}np.ma.where(m, n)",
        f"{vector}np.ma.{rng.choice(['convolve', 'correlate'])}(m, n{propagate})",
        f"{vector}np.ma.{rng.choice(['outer', 'inner', 'outerproduct', 'innerproduct'])}(m, n)",
        f"m = {rng.choice(square)}\nn = {rng.choice(square)}\nnp.ma.dot(m, n{v.keywords(rng, strict=(0.4, 'True'), out=(0.05, 'np.ma.zeros((3, 3))'))})",
        f"m = {rng.choice(square)}\nn = {rng.choice(square)}\nm.dot(n{v.keywords(rng, strict=(0.4, 'True'))})",
        f"m = {rng.choice(square)}\nn = {rng.choice(square)}\n{rng.choice(['np.dot', 'np.matmul', 'np.inner', 'np.vdot', 'np.ma.inner'])}(m, n)",
        f"m = {masked(rng, 'i1', small_shape(rng, 1, 2))}\nnp.ma.choose(m, {rng.choice(['[1, 2, 3]', '[np.ma.masked, 5]', '[m, -m]'])}{v.keywords(rng, mode=(0.7, rng.choice(['0', '1', repr('wrap'), repr('clip')])))})",
        f"{lines}np.ma.{rng.choice(['left_shift', 'right_shift'])}(m, {rng.choice(['1', 'n', 'np.ma.masked'])})",
        f"m = {m}\nm.clip({v.number(rng)}, {v.number(rng)})",
        f"m = {m}\nnp.ma.clip(m, {v.number(rng)}, {v.number(rng)})",
        f"{lines}np.ma.clip(m{v.keywords(rng, a_min=(0.5, '0'), a_max=(0.5, 'n'), min=(0.2, '1'), max=(0.2, 'np.ma.masked'), out=(0.2, output(rng, shape)))})",
    ])  # fmt: skip


# Reductions ------------------------------------------------------------------


def reductions(rng):
    shape = small_shape(rng)
    m = masked(rng, rng.choice(NUMBERS) if rng.random() < 0.92 else None, shape)
    axis = v.axis(rng, len(shape), none=0.15, several=0.1)
    single = v.axis(rng, len(shape), none=0.2, several=0.0)
    result = reduced(shape, axis)
    dtype = rng.choice(["'f4'", "'f8'", "'i8'", "'c16'", "'?'", "'O'", "'i2'"])
    keepdims = rng.choice(["True", "True", "False"])
    first = f"m = {m}\n"
    lines = [first]

    def call(name, *functions, **choices):
        """A method or a function of np.ma or numpy."""
        extra = v.keywords(rng, **choices)
        chosen = rng.random()
        if chosen < 0.5:
            return f"m.{name}({extra[2:]})"
        return f"{'np.ma' if chosen < 0.85 or name in functions else 'np'}.{name}(m{extra})"

    where = {"axis": (0.65, axis), "keepdims": (0.25, keepdims), "out": (0.1, output(rng, result))}
    alone = {"axis": (0.6, single), "out": (0.08, output(rng, reduced(shape, single)))}
    kind = rng.choices(
        [
            lambda: call(rng.choice(["sum", "prod", "mean", "product"]), "product", dtype=(0.15, dtype), **where),
            lambda: call(rng.choice(["var", "std"]), dtype=(0.15, dtype), ddof=(0.3, rng.choice(["1", "2", "0", "0.5"])), mean=(0.05, "1.5"), **where),
            lambda: call(rng.choice(["all", "any"]), **where),
            lambda: call(rng.choice(["min", "max", "ptp"]), "ptp", **where, **({"fill_value": (0.15, "0")} if rng.random() < 0.3 else {})),
            lambda: f"np.ma.{rng.choice(['amin', 'amax', 'anomalies', 'round_'])}(m{v.keywords(rng, axis=(0.3, single))})",
            lambda: call(rng.choice(["cumsum", "cumprod"]), axis=(0.6, single), dtype=(0.2, dtype), out=(0.08, output(rng, shape or (1,)))),
            lambda: call(rng.choice(["argmin", "argmax"]), fill_value=(0.2, "0"), keepdims=(0.2, keepdims), **alone),
            lambda: call("count", "count", axis=(0.7, axis), keepdims=(0.3, keepdims)),
            lambda: call("anom", "anom", axis=(0.6, single), dtype=(0.2, dtype)),
            lambda: call("round", decimals=(0.7, rng.choice(["0", "1", "-1", "2"])), out=(0.1, output(rng, shape))),
            lambda: f"np.ma.median(m{v.keywords(rng, axis=(0.7, axis), keepdims=(0.3, keepdims), overwrite_input=(0.2, 'True'), out=(0.08, output(rng, result)))})",
            lambda: average(rng, shape),
            lambda: f"np.ma.count_masked(m{v.keywords(rng, axis=(0.6, axis))})",
            lambda: call("trace", offset=(0.4, rng.choice(["1", "-1", "0", "9"])), axis1=(0.1, "1"), axis2=(0.1, "0"), dtype=(0.1, dtype)),
            lambda: covariance(rng),
            lambda: f"np.{rng.choice(['nansum', 'nanmax', 'median', 'percentile', 'average', 'amax', 'count_nonzero'])}(m{rng.choice(['', ', 50', ', axis=0'])})",
            lambda: f"np.ma.apply_along_axis({rng.choice(['np.ma.sum', 'np.ma.median', 'lambda x: x[0]', 'lambda x: x', 'np.ma.sort', 'lambda x: 1'])}, {single}, m)",
            lambda: f"np.ma.apply_over_axes({rng.choice(['np.ma.sum', 'np.ma.max', 'np.sum'])}, m, {rng.choice([axis, single, '[0]'])})",
        ],
        [6, 4, 2, 4, 0.5, 2, 2, 2, 1, 1, 5, 3, 1, 1.5, 3, 1, 2, 1],
    )[0]
    lines.append(kind())
    if lines[1].startswith("m = "):
        return lines[1]
    return "".join(lines)


def average(rng, shape):
    axis = v.axis(rng, len(shape), none=0.2, several=0.1)
    weights = rng.choice([masked(rng, rng.choice(NUMBERS), shape), v.array(rng, rng.choice(["f8", "i4"]), shape), "[1, 2, 3]", "np.arange(m.shape[0])", "None"])
    return f"np.ma.average(m{v.keywords(rng, axis=(0.7, axis), weights=(0.7, weights), returned=(0.4, 'True'), keepdims=(0.2, 'True'))})"


def covariance(rng):
    """Covariances of small numbers. A mean can be a third, so the last digits are left out."""
    m = masked_exact(rng, rng.choice(["i4", "f8", "u1", "f4"]), v.shape(rng, rng.choice([1, 2, 2]), 4))
    given = v.chosen(rng, y=(0.4, "m[::-1]"), rowvar=(0.4, "False"), allow_masked=(0.3, rng.choice(["True", "False"])))
    function = "corrcoef"
    if rng.random() < 0.7:
        function = "cov"
        given |= v.chosen(rng, bias=(0.2, "True"), ddof=(0.2, rng.choice(["0", "1", "1.5"])))
    return f"m = {m}\nnp.round(np.ma.{function}(m{v.shuffled(rng, given)}), 6) + 0.0"


# Functions that know nothing of masks -----------------------------------------
#
# What they make of a masked array depends on the classes that they keep, on when
# `__array_finalize__` is called and with what, and on the methods that they use.

UNAWARE = [
    "all(m)", "any(m, axis=0)", "angle(m)", "append(m, n)", "append(m, m, axis=0)", "apply_along_axis(np.sum, 0, m)",
    "apply_along_axis(np.sort, -1, m)", "apply_over_axes(np.sum, m, [0])", "argmax(m)", "argmin(m, axis=0)",
    "argpartition(m, 0)", "argsort(m)", "argsort(m, axis=None)", "argwhere(m)", "around(m, 1)", "array(m, copy=None)",
    "array(m, subok=True)", "array(m, subok=True, ndmin=3)", "array(m, order='F', subok=True)", "array([m, m])",
    "array([m, m], subok=True)", "array(m, dtype='O')", "array([*m])", "array_equal(m, n)", "array_equiv(m, n)",
    "array_repr(m)", "array_split(m, 2)", "array_str(m)", "asanyarray(m, dtype='f4')", "asarray(m)", "asarray(m, dtype='f8')",
    "asarray_chkfinite(m)", "ascontiguousarray(m)", "asfortranarray(m)", "astype(m, 'f4')", "astype(m, m.dtype, copy=False)",
    "atleast_1d(m)", "atleast_2d(m)", "atleast_3d(m, n)", "average(m, axis=0)", "average(m, weights=m)", "block([[m, m], [m, m]])",
    "broadcast(m, n).shape", "broadcast_arrays(m, n)", "broadcast_arrays(m, n, subok=True)", "broadcast_to(m, (2, *m.shape))",
    "broadcast_to(m, (2, *m.shape), subok=True)", "clip(m, 1, 3)", "clip(m, n, None)", "column_stack([m, m])", "common_type(m)",
    "compress([1, 0], m, axis=0)", "concatenate([m, m])", "concatenate([m, m.data], axis=None)", "copy(m)", "copy(m, subok=True)",
    "concatenate([m], dtype='f4', casting='unsafe')", "count_nonzero(m)", "count_nonzero(m, axis=0)", "cumsum(m)",
    "cumprod(m, axis=0)", "cumulative_sum(m, axis=0)", "delete(m, 0)", "delete(m, [0, -1], axis=0)", "diag(m)", "diagflat(m)",
    "diagonal(m)", "diff(m)", "diff(m, axis=0, prepend=0)", "digitize(m, [0, 2])", "dstack([m, m])", "ediff1d(m)",
    "empty_like(m).mask", "expand_dims(m, 0)", "extract(m > 0, m)", "fix(m)", "flatnonzero(m)", "flip(m)", "flip(m, 0)",
    "full_like(m, 3)", "full_like(m, n)", "gradient(m)", "histogram(m, bins=3)", "histogram(m, bins=[0, 1, 2], weights=m)",
    "hsplit(m, 1)", "hstack([m, m])", "imag(m)", "insert(m, 0, 1)", "insert(m, 1, m[0], axis=0)", "interp(m, [0, 1, 2], [3, 4, 5])",
    "intersect1d(m, n)", "isclose(m, n)", "isclose(m, m, equal_nan=True)", "allclose(m, n)", "iscomplex(m)", "iscomplexobj(m)",
    "isin(m, [1, 2])", "isposinf(m)", "isreal(m)", "kron(m, m)", "lexsort((m, m))", "lib.stride_tricks.sliding_window_view(m, 1)",
    "lib.stride_tricks.as_strided(m, subok=True)", "lib.stride_tricks.sliding_window_view(m, 1, subok=True)", "mean(m, axis=0)",
    "mean(m, keepdims=True)", "median(m)", "median(m, axis=0)", "meshgrid(m, m)", "min_scalar_type(m)", "moveaxis(m, 0, -1)",
    "nan_to_num(m)", "nanmax(m)", "nanmean(m, axis=0)", "nanmedian(m)", "nansum(m, axis=0)", "nanstd(m)", "nonzero(m)",
    "ones_like(m)", "pad(m, 1)", "pad(m, 1, mode='edge')", "pad(m, (1, 2), mode='mean')", "partition(m, 0)", "percentile(m, 30)",
    "quantile(m, [0.5, 1], axis=0)", "piecewise(m, [m > 0], [1, -1])", "polyval([1, 2], m)", "prod(m, axis=0)", "ptp(m)",
    "ptp(m, axis=0)", "ravel(m)", "ravel(m, order='F')", "real(m)", "real_if_close(m)", "repeat(m, 2)", "repeat(m, 2, axis=0)",
    "require(m, requirements='F')", "require(m, 'f4', ['C', 'E'])", "reshape(m, -1)", "resize(m, (2, 3))", "result_type(m, n)",
    "roll(m, 1)", "roll(m, 1, axis=0)", "rollaxis(m, -1)", "rot90(m)", "searchsorted(np.sort(m, axis=None), n)",
    "searchsorted([0, 1], m)", "select([m > 0, m < 0], [m, -m])", "setdiff1d(m, n)", "sinc(m)", "sort(m, axis=0)", "sort(m, axis=None)",
    "sort_complex(m)", "split(m, 1)", "squeeze(m)", "stack([m, m])", "stack([m, m], axis=-1)", "std(m, axis=0)",
    "sum(m, axis=0, keepdims=True)", "sum(m, where=[True])", "sum(m, initial=5)", "swapaxes(m, 0, -1)", "take(m, [0, -1])",
    "take(m, 0, axis=0)", "take(m, 0)", "take_along_axis(m, np.argsort(m, 0), 0)", "tile(m, 2)", "trace(m)", "transpose(m)",
    "trapezoid(m)", "tril(m)", "triu(m, 1)", "trim_zeros(m)", "union1d(m, n)", "unique(m)", "unique(m, axis=0)",
    "unique(m, return_index=True, return_inverse=True, return_counts=True)", "unwrap(m)", "var(m)", "var(m, axis=0, ddof=1)",
    "vectorize(lambda x: x + 1)(m)", "vsplit(m, 1)", "vstack([m, m])", "where(m > 0, m, 0)", "where(m > 0, 0, n)", "where(m)",
    "zeros_like(m)", "nditer(m).operands", "nditer([m, None]).operands[1].shape", "matrix_transpose(m)", "unstack(m)",
    "frombuffer(m.tobytes(), m.dtype)", "can_cast(m.dtype, 'i4')", "may_share_memory(m, m)", "isscalar(m)", "iterable(m)",
    "asmatrix(m)", "char.add(m, m)", "strings.upper(m)", "linalg.diagonal(m)", "i0(m)", "nanpercentile(m, 50, axis=0)",
]  # fmt: skip
# These add products. The numbers are small ones, and the last digits are left out.
PRODUCTS = [
    "dot(m, n)", "inner(m, n)", "vdot(m, n)", "outer(m, n)", "tensordot(m, n, 0)", "tensordot(m, n, 1)", "matmul(m, n)", "vecdot(m, m)",
    "einsum('...i,...i', m, m)", "einsum('i...->...', m)", "linalg.norm(m)", "linalg.norm(m, axis=0)", "cov(m)", "corrcoef(m)",
    "convolve(m, n)", "correlate(m, n, 'full')", "fft.fft(m)", "fft.rfft(m, axis=0)", "linalg.det(m)", "linalg.matrix_power(m, 2)",
    "cross(m, m)", "polyfit([1, 2, 3], m, 1)", "linalg.multi_dot([m, n])",
    "matmul(m, m, out=m)",
]  # fmt: skip
CHANGES = [
    "copyto(m, n)", "copyto(m, 5, where=m > 0)", "copyto(m.data, n)", "putmask(m, m > 0, 1)", "putmask(m, [1, 0], n)", "place(m, m > 0, [1])",
    "put(m, 0, 1)", "put(m, [0, -1], n)", "put_along_axis(m, np.argsort(m, 0), 0, 0)", "fill_diagonal(m, 5)", "add(m, 1, out=m)",
    "add.at(m, 0, n)", "sum(m, axis=0, out=m[0])", "cumsum(m, out=m)", "clip(m, 0, 1, out=m)", "take(m, [0, 1], out=m)",
    "ndarray.sort(m)", "ndarray.partition(m, 0)", "ndarray.fill(m, 3)", "ndarray.__setitem__(m, 0, n)", "nan_to_num(m, copy=False)",
    "maximum.accumulate(m, out=m)", "concatenate([m, m], out=np.ma.zeros(2 * len(m)))",
]  # fmt: skip


def unaware(rng):
    shape = small_shape(rng, 1, 1, 2, 2, 3, 0)
    chosen = rng.random()
    if chosen < 0.15:
        lines = "".join(f"{name} = {masked_exact(rng, rng.choice(NUMBERS), small_shape(rng, 1, 2))}\n" for name in "mn")
        return f"{lines}r = np.round(np.{rng.choice(PRODUCTS)}, 6) + 0.0"
    other = v.mostly(rng, [masked(rng, None, v.broadcastable(rng, shape))], ["5", "np.ma.masked", "[1]", "None"], 0.2)
    lines = f"m = {masked(rng, None, shape)}\nn = {other}\n"
    if chosen < 0.3:
        return f"{lines}r = np.{rng.choice(CHANGES)}"
    return f"{lines}r = np.{rng.choice(UNAWARE)}"


# Masked arrays of small integers in other places than the first: indices, conditions, values. `D` is a plain array.
ARGUMENTS = [
    "take(D, m)", "take(D, m, mode='wrap')", "take(D, m, out=np.zeros(m.shape, int), mode='clip')", "compress(m, D)", "compress(m, D, 0, n)",
    "choose(m, [D[:2], 5], mode='clip')", "choose(m, (n, m), mode='wrap')", "choose(0, m)", "choose(0, [m, n])", "choose([[0], [1]], [m, n], out=n)",
    "bincount(m)", "bincount(D[:len(m)], m)", "digitize([1, 2], m)", "interp([0, 1], m, m)", "repeat(D[:len(m)], m)", "repeat(D, m)",
    "put(D, m, 5, mode='wrap')", "put(D, 0, m)", "put(D, m, m)", "putmask(D[:m.size], m, 7)", "putmask(D, D > 5, m)", "place(D, D > 5, m)",
    "place(D[:m.size], m, [7, 8])", "copyto(D[:m.size], m, casting='unsafe')", "copyto(D[:len(m)], 5, where=m)", "insert(D, m, 5)",
    "insert(D, 0, m)", "delete(D, m)", "unravel_index(m, (9, 9))", "ravel_multi_index((m, m), (9, 9), mode='wrap')", "packbits(m)", "unpackbits(m)",
    "take_along_axis(m, np.argsort(m, 0), 0)", "ndarray.__getitem__(D, m)", "ndarray.__getitem__(D, (m, n))", "ndarray.__setitem__(D, m, m)",
    "ndarray.__setitem__(D, slice(m.size), m)", "ndarray.__setitem__(D, m, 3)", "ndarray.__getitem__(m, m)", "searchsorted(m, [1, 2])",
    "searchsorted([1, 2, 3], [2], sorter=m)", "where(m, m, 0)", "where(m, D[0], m)", "histogram(D, bins=m)", "isin(D, m)", "setxor1d(D, m)",
    "fromiter(m, float)", "linspace(m, 5, 3)", "full((2, m.size), m)", "add.at(D, m, 1)", "add.at(D, 0, m)", "add.reduceat(D, m)",
    "sum(D[:len(m)], where=m)", "add(D[:len(m)], 1, where=m, out=D[:len(m)])", "split(D, m)", "tile(m, 2)", "tile([1, 2], m)", "arange(m[0])",
    "zeros(m)", "full(3, m[0])", "roll(D, m)", "partition(D, m)", "ndarray.view(D, np.ma.MaskedArray).put(m, m)", "nditer([m, D[0]]).operands",
]  # fmt: skip


def arguments(rng):
    lines = "".join(f"{name} = {masked_exact(rng, rng.choice(['i8', 'i8', 'i4', 'u1', '?', '>i2', 'u8']), small_shape(rng, 1, 1, 1, 2, 0))}\n" for name in "mn")
    use = rng.choice(["D.flat[m]", "D.flat.__setitem__(m, 5)", "D.flat.__setitem__(m, m)", f"np.{rng.choice(ARGUMENTS)}", f"np.{rng.choice(ARGUMENTS)}"])
    return f"D = np.arange(12)\n{lines}r = {use}"


OWN = """class Own(np.ma.MaskedArray):
    def __array_finalize__(self, origin):
        super().__array_finalize__(origin)
        seen.append((type(origin).__name__, self.shape, self.dtype))
"""
METHODS = [
    "m + 1", "2 - m", "m * m", "m / m", "m ** 2", "-m", "m > 0", "m == m", "m[0]", "m[:]", "m[[0, -1]]", "m[m > 0]", "m[...]", "m[0, ...]",
    "m.sum()", "m.sum(axis=0)", "m.mean(axis=0)", "m.max()", "m.min(axis=0)", "m.std()", "m.cumsum()", "m.prod(axis=0)", "m.all()", "m.argmax()",
    "m.copy()", "m.view()", "m.view(np.ndarray)", "m.astype('f4')", "m.reshape(-1)", "m.ravel()", "m.T", "m.flatten()", "m.squeeze()",
    "m.filled(0)", "m.compressed()", "m.data", "m.mask", "m.take([0])", "m.repeat(2)", "m.sort()", "m.argsort()", "m.swapaxes(0, -1)", "m.real",
    "m.fill(3)", "m.put(0, 5)", "m.clip(0, 1)", "m.round()", "m.dot(m)", "m.tolist()", "m.nonzero()", "m.diagonal()", "m.trace()", "m.item(0)",
    "m.byteswap()", "m.conj()", "m.searchsorted(1)", "list(m)", "str(m)", "repr(m)", "m.__setitem__(0, 1)", "m.__iadd__(1)", "m.flat[0]",
    "m.__setitem__(0, np.ma.masked)", "abs(m)", "m & m", "divmod(m, 2)", "m.__copy__()", "np.ma.array(m)", "np.ma.array(m, copy=True)",
]  # fmt: skip


def own(rng):
    """Instances of a class that takes note of every new one."""
    if rng.random() < 0.3:
        text = arguments(rng)
        return f"seen = []\n{OWN}{text}".replace("\nr = ", "\nm = m.view(Own)\nr = ") + "\ndel Own"
    m = masked_exact(rng, rng.choice(NUMBERS), small_shape(rng, 1, 1, 2, 2, 3, 0))
    use = rng.choice([rng.choice(METHODS), f"np.{rng.choice(UNAWARE + CHANGES)}", f"np.ma.{rng.choice(UNARY)}(m)", f"np.ma.{rng.choice(BINARY)}(m, n)"])
    return f"seen = []\n{OWN}m = {m}.view(Own)\nn = {rng.choice(['m[::-1]', '2', 'm.data', 'np.ma.array(m)'])}\nr = {use}\ndel Own"


# Indexing --------------------------------------------------------------------


def one_index(rng, n):
    """An index for an axis of length n."""
    chosen = rng.random()
    if chosen < 0.35:
        return str(rng.randint(-n, max(n - 1, 0)))
    if chosen < 0.7:
        return rng.choice([":", "1:", ":-1", "::2", "::-1", "5:", ":0", "-2:", "1:2"])
    if chosen < 0.85:
        return str([rng.randint(-n, max(n - 1, 0)) for _ in range(rng.randint(0, 3))]) if n else "[]"
    return str([rng.random() < 0.5 for _ in range(n)])


def index(rng, shape):
    """An index for an array of a shape."""
    if rng.random() < 0.06:
        return rng.choice(["9", "None", "...", "()", "np.ma.masked", "'f0'", "1.5", "[[0], [0]]", "np.array(0)", "True", "(0, 0, 0, 0)", "'a'", "['a']"])
    if rng.random() < 0.12:
        return rng.choice(["m.mask", "~m.mask", "m > 0", "(m > 0).filled(False)", "m == m", "np.ma.nonzero(m)", "np.ix_(*[[0]] * m.ndim)"])
    kept = shape[: rng.randint(1, len(shape))] if shape else ()
    text = ", ".join(one_index(rng, n) for n in kept) or "..."
    return f"..., {one_index(rng, shape[-1])}" if len(shape) > 1 and rng.random() < 0.1 else text


def field(rng, dtype):
    if dtype == "i4,f8":
        return rng.choice(["'f0'", "'f1'", "['f0', 'f1']", "['f1']"])
    names = [f[0] for f in dtype]
    return rng.choice([repr(rng.choice(names)), repr([names[0]]), repr(names[::-1])])


def assigned(rng, dtype, shape):
    """A value to assign to elements."""
    if isinstance(dtype, list) or "," in dtype:
        return rng.choice(["np.ma.masked", "m[0]", "(1, 2)", "np.zeros((), m.dtype)", "0", "np.ma.array((1, 2), mask=(0, 1), dtype='i4,f8')"])
    chosen = rng.random()
    if chosen < 0.3:
        return "np.ma.masked"
    if chosen < 0.65:
        return v.element(rng, dtype)
    if chosen < 0.75:
        return rng.choice(["np.ma.array(7, mask=True)", "np.ma.array(7, mask=False)", "None", "'a'", "[]", "[1, np.ma.masked]", "m", "m[::-1]", "np.nan"])
    return masked(rng, dtype if rng.random() < 0.7 else rng.choice(NUMBERS), v.broadcastable(rng, shape[1:] if shape else ()))


def step(rng, dtype, shape):
    """A statement that reads or changes `m`, or its mask."""
    where = index(rng, shape)
    value = assigned(rng, dtype, shape)
    structured = isinstance(dtype, list) or "," in dtype
    if structured and rng.random() < 0.4:
        name = field(rng, dtype)
        return rng.choice([
            f"r = m[{name}]", f"m[{name}] = {value}", f"m[{name}].mask = {rng.choice(['True', '[1, 0]', 'False'])}", f"m[{name}][0] = np.ma.masked",
            f"r = m[0][{name}]", f"m[0][{name}] = np.ma.masked", f"r = m.mask[{name}]", f"m.mask[{name}] = 1", f"r = m[0].mask, m[0].filled(), len(m[0]), list(m[0])",
            "r = m.recordmask", "r = m[0].tolist(), str(m[0]), repr(m[0])", "r = m[0] == m[0], m[0] == (1, 2)", "r = m == m, m != m[::-1]",
        ])  # fmt: skip
    chosen = rng.random()
    if chosen < 0.25:
        return f"r = m[{where}]"
    if chosen < 0.55:
        return f"m[{where}] = {value}"
    if chosen < 0.65:
        flags = v.mostly(rng, [mask(rng, shape, dtype)], ["np.ma.masked", "(0, 1)", "'a'", "m"], 0.05)
        return rng.choice([f"m.mask = {flags}", f"m.mask[{where}] = {rng.choice(['1', '0', 'True'])}", f"m[{where}].mask = {flags}", f"m._set_mask({flags}, copy=True)"])
    if chosen < 0.78:
        return rng.choice([
            "m.harden_mask()", "m.soften_mask()", "m.unshare_mask()", "m.shrink_mask()", "r = m.sharedmask, m.hardmask, m.baseclass", "np.ma.harden_mask(m)",
            "np.ma.soften_mask(m)", "m.mask = np.ma.nomask", "n = m[:]", "n = m.view()", "n = np.ma.array(m, copy=False)", "n = np.ma.array(m, copy=True)",
        ])  # fmt: skip
    if chosen < 0.88:
        i = rng.choice(["0", "-1", "1:3", "[0, 1]", "::2", "99"])
        return rng.choice([f"r = m.flat[{i}]", f"m.flat[{i}] = {value}", "m.flat = 3", "r = list(m.flat)", "r = [x for x in m]", "r = m.flat.dataiter.index, next(m.flat)"])
    if chosen < 0.96:
        at = rng.choice(["0", "[0, 1]", "[-1, 0, 0]", "[]", "99", "np.ma.array([0, 1], mask=[0, 1])"])
        mode = rng.choice(["", ", mode='wrap'", ", mode='clip'", ", mode='raise'"])
        return rng.choice([
            f"m.put({at}, {value}{mode})", f"np.ma.put(m, {at}, {value}{mode})", f"np.ma.putmask(m, {mask(rng, shape)}, {value})", f"r = m.take({at}, {v.axis(rng, len(shape), 0.3, 0)}{mode})",
            f"np.put(m, {at}, {value})", f"np.copyto(m, {value})", f"m.fill({value})", f"r = np.ma.take(m, {at}{mode})", f"np.place(m, {mask(rng, shape)}, [1, 2])",
        ])  # fmt: skip
    return rng.choice([f"m.data[{where}] = {value}", f"m._data[{where}] = {value}", "m.dtype = 'i4'", "m.shape = (-1,)", f"m.fill_value = {fill_value(rng, dtype)}", "m.real = 5", "m.imag = 1", "del m[0]", "m.data = 3"])


def indexing(rng):
    """Reading and assigning elements, with soft, hard and shared masks."""
    dtype = v.mostly(rng, NUMBERS, OTHERS + STRUCTS * 2, 0.3)
    shape = small_shape(rng, 0, 1, 1, 1, 2, 2, 3)
    lines = [f"m = {masked(rng, dtype, shape, 0.2)}"]
    lines += [step(rng, dtype, shape) for _ in range(rng.randint(1, 4))]
    return "\n".join(lines)


# Shapes ----------------------------------------------------------------------


def shapes(rng):
    dtype = any_dtype(rng)
    shape = small_shape(rng, 1, 1, 2, 2, 3)
    m = masked(rng, dtype, shape)
    axis = v.axis(rng, len(shape), none=0.1, several=0.0)
    n = masked(rng, dtype if rng.random() < 0.7 else None, shape if rng.random() < 0.8 else None)
    size = 1
    for length in shape:
        size *= length
    new = rng.choice(["-1", "(-1,)", "(1, -1)", f"({size},)", f"({size}, 1)", "(2, -1)", "(3, 3)", "()"])
    order = rng.choice(["'C'", "'F'", "'A'", "'K'", "'X'"])
    lines = f"m = {m}\n"
    both = f"{lines}n = {n}\n"
    several = rng.choice(["[m, n]", "(m, n)", "[m, n.data]", "[m]", "[m, [1, 2]]", "[n, m, n]", "[]"])
    return rng.choice([
        f"{lines}r = m.reshape({new}{v.keywords(rng, order=(0.3, order))})",
        f"{lines}r = np.ma.reshape(m, {new}{v.keywords(rng, order=(0.3, order))})",
        f"{lines}r = m.ravel({v.keywords(rng, order=(0.5, order))[2:]}), m.flatten({v.keywords(rng, order=(0.5, order))[2:]})",
        f"{lines}r = np.ma.resize(m, {rng.choice(['(5,)', '3', '(2, 4)', '0', '()', '(0, 2)'])})",
        f"{lines}m.resize({new})",
        f"{lines}r = m.{rng.choice(['T', 'mT', 'transpose()', 'squeeze()', 'swapaxes(0, -1)', 'diagonal()', 'diagonal(1)', 'compressed()', 'nonzero()', 'iscontiguous()'])}",
        f"{lines}r = np.ma.{rng.choice(['transpose', 'squeeze', 'ravel', 'compressed', 'nonzero', 'diagonal', 'copy'])}(m)",
        f"{lines}r = np.ma.{rng.choice(['expand_dims(m, 0)', 'expand_dims(m, -1)', 'swapaxes(m, 0, 1)', 'transpose(m, (1, 0))', 'squeeze(m, 0)', 'expand_dims(m, (0, 2))'])}",
        f"{lines}r = m.repeat({rng.choice(['2', '[1, 2]', '0', 'np.ma.array(2)'])}, {axis})",
        f"{lines}r = np.ma.repeat(m, {rng.choice(['2', '0', '[2]'])}{v.keywords(rng, axis=(0.6, axis))})",
        f"{lines}r = m.compress({mask(rng, shape[:1])}{v.keywords(rng, axis=(0.7, axis))})",
        f"{lines}r = np.ma.compress({mask(rng, shape[:1])}, m{v.keywords(rng, axis=(0.7, axis))})",
        f"{both}r = np.ma.concatenate({several}{v.keywords(rng, axis=(0.6, axis))})",
        f"{both}r = np.ma.append(m, n{v.keywords(rng, axis=(0.6, axis))})",
        f"{both}r = np.ma.{rng.choice(['vstack', 'hstack', 'dstack', 'column_stack', 'row_stack'])}({several})",
        f"{both}r = np.ma.{rng.choice(['vstack', 'hstack', 'stack'])}({several}, dtype={v.dtype(rng, ['f8', 'i4', 'c16'])}{v.keywords(rng, casting=(0.5, rng.choice([repr('unsafe'), repr('safe')])))})",
        f"{both}r = np.ma.stack({several}{v.keywords(rng, axis=(0.6, axis), out=(0.1, output(rng, (2, *shape))))})",
        f"{both}r = np.{rng.choice(['concatenate', 'vstack', 'hstack', 'stack'])}({several})",
        f"{both}r = np.ma.{rng.choice(['atleast_1d', 'atleast_2d', 'atleast_3d'])}({rng.choice(['m', 'm, n', '5', ''])})",
        f"{lines}r = np.ma.hsplit(m, {rng.choice(['2', '1', '[1]', '3'])})",
        f"{lines}r = np.{rng.choice(['split(m, 2)', 'array_split(m, 2)', 'broadcast_to(m, (2,) + m.shape)', 'broadcast_to(m, (2,) + m.shape, subok=True)', 'tile(m, 2)', 'rot90(m)', 'flip(m)'])}",
        # With a hard mask, masked elements are not copied to the new array.
        f"{lines}r = np.roll(m, 1).filled(0)",
        f"{lines}r = np.ma.{rng.choice(['diag', 'diagflat'])}(m{v.keywords(rng, k=(0.5, rng.choice(['1', '-1', '5'])))})",
        f"{lines}r = np.ma.mr_[m, {rng.choice(['1', '1:3', 'm', '[1, 2]', 'np.ma.masked'])}]",
        f"{lines}r = np.ma.mr_['0', m, m]",
        f"{lines}r = np.ma.diff(m{v.keywords(rng, n=(0.4, rng.choice(['0', '1', '2', '-1'])), axis=(0.4, axis), prepend=(0.2, '0'), append=(0.2, 'np.ma.masked'))})",
        f"{lines}r = m.view({rng.choice(['np.ndarray', repr('i4'), repr('u1'), 'type=np.ndarray', 'fill_value=3', 'np.float64, np.ma.MaskedArray', repr('i4,i4'), 'np.matrix'])})",
        f"{lines}r = m.astype({v.dtype(rng, ['i8', 'f8', 'f4', 'S5', 'U3', 'O', '?', 'c16', 'i4,f8'])})",
        f"{lines}r = np.ma.ndenumerate(m{v.keywords(rng, compressed=(0.5, 'False'))})\nr = list(r)",
    ])  # fmt: skip


# Masked parts ----------------------------------------------------------------


def parts(rng):
    """Functions that look for masked rows, columns, and runs of elements."""
    dtype = rng.choice(NUMBERS)
    shape = small_shape(rng, 1, 2, 2, 2, 3)
    lines = f"m = {masked(rng, dtype, shape)}\n"
    line = f"m = {masked(rng, dtype, (rng.choice([1, 3, 5, 8]),))}\n"
    axis = v.axis(rng, len(shape), none=0.2, several=0.15)
    x = [f"np.ma.array({[rng.randint(-4, 4) for _ in range(6)]}, mask={[int(rng.random() < 0.2) for _ in range(6)]})" for _ in range(2)]
    fit = v.keywords(rng, w=(0.3, "[1, 2, 1, 1, 0.5, 1]"), full=(0.2, "True"), cov=(0.2, "True"), rcond=(0.1, "1e-10"))
    return rng.choice([
        f"{lines}np.ma.{rng.choice(['compress_rows', 'compress_cols'])}(m)",
        f"{lines}np.ma.{rng.choice(['compress_rowcols', 'compress_nd', 'mask_rowcols'])}(m{v.keywords(rng, axis=(0.7, axis))})",
        f"{lines}np.ma.{rng.choice(['mask_rows', 'mask_cols'])}(m{v.keywords(rng, axis=(0.1, '0'))})",
        f"{line}np.ma.{rng.choice(['clump_masked', 'clump_unmasked', 'flatnotmasked_contiguous', 'flatnotmasked_edges'])}(m)",
        f"{lines}np.ma.{rng.choice(['notmasked_edges', 'notmasked_contiguous'])}(m{v.keywords(rng, axis=(0.7, axis))})",
        f"{line}np.ma.vander(m{v.keywords(rng, n=(0.5, rng.choice(['2', '0', '4'])))})",
        f"{line}np.ma.ediff1d(m{v.keywords(rng, to_end=(0.4, rng.choice(['9', '[1, 2]', 'np.ma.masked'])), to_begin=(0.4, rng.choice(['9', '[1, 2]', 'np.ma.masked'])))})",
        f"x = {x[0]}\ny = {x[1]}\nnp.round(np.ma.polyfit(x, y, {rng.choice(['0', '1', '2'])}{fit})[0], 6) + 0.0",
        f"{lines}m.compressed(), np.ma.count(m), np.ma.is_masked(m)",
    ])  # fmt: skip


# Sorting and sets ------------------------------------------------------------


def sorting(rng):
    dtype = v.mostly(rng, NUMBERS, ["O", "S3", "U2", "M8[D]", "m8[s]", "i4,f8"], 0.2)
    shape = small_shape(rng, 1, 1, 1, 2, 2, 3)
    axis = v.axis(rng, len(shape), none=0.1, several=0.0)
    m = masked(rng, dtype, shape)
    n = masked(rng, dtype if rng.random() < 0.8 else rng.choice(NUMBERS), small_shape(rng, 1, 2))
    keys = v.keywords(
        rng,
        axis=(0.6, axis),
        kind=(0.3, rng.choice(["'stable'", "'mergesort'", "'heapsort'", "None", "'quicksort'"])),
        endwith=(0.4, rng.choice(["False", "True", "None"])),
        fill_value=(0.15, "0"),
        stable=(0.08, rng.choice(["True", "False"])),
        order=(0.05, "'f1'"),
    )
    kth = rng.choice(["0", "1", "-1", "(0, 1)", "9"])
    unique = v.keywords(rng, assume_unique=(0.2, "True"))
    invert = v.keywords(rng, invert=(0.3, "True"))
    lines = f"m = {m}\n"
    both = f"{lines}n = {n}\n"
    return rng.choice([
        f"{lines}m.sort({keys[2:]})",
        f"{lines}r = np.ma.sort(m{keys})",
        f"{lines}r = m.argsort({keys[2:]})",
        f"{lines}r = np.ma.argsort(m{keys})",
        f"{lines}r = np.sort(m{v.keywords(rng, axis=(0.5, axis))})",
        f"{lines}m.partition({kth}{v.keywords(rng, axis=(0.5, axis))})",
        f"{lines}r = m.argpartition({kth}{v.keywords(rng, axis=(0.5, axis))})",
        f"{lines}r = np.ma.unique(m{v.keywords(rng, return_index=(0.4, 'True'), return_inverse=(0.4, 'True'))})",
        f"{both}r = np.ma.{rng.choice(['intersect1d', 'setxor1d', 'setdiff1d'])}(m, n{unique})",
        f"{both}r = np.ma.union1d(m, n)",
        f"{both}r = np.ma.{rng.choice(['in1d', 'isin'])}(m, n{unique}{invert})",
        f"{lines}r = np.{rng.choice(['unique(m)', 'searchsorted(m, 1)', 'argsort(m)', 'lexsort((m, m))', 'partition(m, 0)', 'nonzero(m)', 'argwhere(m)'])}",
        f"{lines}r = m.searchsorted({rng.choice(['0', '[1, 2]', 'np.ma.masked'])})",
    ])  # fmt: skip


# Printing, copies, pickles ---------------------------------------------------


def printing(rng):
    dtype = v.mostly(rng, NUMBERS, OTHERS + STRUCTS, 0.4)
    m = masked(rng, dtype, small_shape(rng, 0, 1, 1, 2, 2, 3))
    if rng.random() < 0.15:
        shape = rng.choice(["1200", "(3, 500)", "(40, 40)", "(120, 2)", "(2, 101)", "1600"])
        m = f"np.ma.masked_equal(np.arange(np.prod({shape})).reshape({shape}) % 7, 3)"
    how = rng.choice(["str(m)", "repr(m)", "repr(m)", "str(m), repr(m)", "f'{m}'", "print(m)", "repr(m[0])", "'%s' % m", "repr(m.T)", "np.array2string(m)"])
    if rng.random() < 0.3:
        keys = v.keywords(
            rng, threshold=(0.4, rng.choice(["3", "0", "5"])), edgeitems=(0.4, "1"), precision=(0.4, "2"), linewidth=(0.3, rng.choice(["20", "40"])),
            legacy=(0.3, rng.choice(["'1.13'", "'1.21'", "'1.25'", "'2.1'"])), suppress=(0.2, "True"),
        )  # fmt: skip
        return f"m = {m}\nwith np.printoptions({keys[2:]}):\n    r = {how}"
    if rng.random() < 0.15:
        display = rng.choice(["'N/A'", "'-'", "''", "3", "None"])
        return (
            f"m = {m}\noption = np.ma.masked_print_option\nold = option.display(), option.enabled()\ntry:\n    option.set_display({display})\n"
            f"    option.enable({rng.choice(['1', '1', '0'])})\n    r = {how}, option.enabled(), str(option)\n"
            "finally:\n    option.set_display(old[0])\n    option.enable(old[1])"
        )
    if rng.random() < 0.15:
        text = rng.choice(["{}", "{:d}", "{:>8}", "{:5.2f}", "{!r}"])
        return f"m = {m}\n{text!r}.format({rng.choice(['np.ma.masked', 'm', 'm[0]', 'm.flat[0]'])})"
    return f"m = {m}\n{how}"


def copies(rng):
    dtype = any_dtype(rng)
    shape = small_shape(rng, 0, 1, 1, 2, 2, 3)
    lines = f"m = {masked(rng, dtype, shape)}\n"
    fill = v.mostly(rng, [fill_value(rng, dtype)], ["None"], 0.3)
    if rng.random() < 0.05:
        flags = rng.choice(["", ", mask=(0, 1)", ", mask=True", ", mask=np.ma.nomask", ", (1, 0)", ", mask=[1]"])
        extra = v.keywords(rng, dtype=(0.5, rng.choice(["'i4,f8'", "'i4'", "None"])), fill_value=(0.2, "(7, 7)"), hardmask=(0.3, "True"), copy=(0.2, "True"), subok=(0.1, "False"))
        use = rng.choice(["", "\nx = str(r), repr(r), len(r), r.filled(), r.tolist()", "\nr['f0'] = np.ma.masked", "\nx = list(r), r[0], r['f1']", "\nr[1] = 5\nr.mask = 0"])
        return f"r = np.ma.mvoid({rng.choice(['(1, 2.5)', 'np.zeros((), ' + repr('i4,f8') + ')', 'np.void(b' + repr('ab') + ')', '3'])}{flags}{extra}){use}"
    return rng.choice([
        f"{lines}n = m.view()\nm.ids() == n.ids(), np.ma.ids(m)[0] == m.ids()[0], type(m.ids()[1])",
        f"{lines}import pickle\nr = pickle.loads(pickle.dumps(m{rng.choice(['', ', protocol=0', ', protocol=2', ', protocol=5'])}))",
        f"{lines}import copy\nr = copy.{rng.choice(['copy', 'deepcopy'])}(m)",
        f"{lines}r = m.copy({rng.choice(['', repr('F'), 'order=' + repr('A')])})",
        f"{lines}r = m.tolist({fill})",
        f"{lines}r = m.tobytes({fill}, {rng.choice([repr('C'), repr('F'), 'None', repr('A')])})" if dtype != "O" else f"{lines}m.tobytes",
        f"{lines}r = m.toflex()",
        f"{lines}r = m.torecords().dtype",
        f"{lines}r = m.__reduce__()[1:], m.__getstate__()",
        # This would make the constant writeable.
        f"{lines}m.__setstate__(m.__getstate__())".replace("m = np.ma.masked\n", "m = np.ma.array(3)\n"),
        f"{lines}m.tofile('nowhere')",
        f"{lines}r = np.array(m), np.asarray(m), np.asanyarray(m), np.array(m, copy=True, subok=True)",
        f"{lines}r = np.array([m, m]), np.array(m, dtype={v.dtype(rng, ['f8', 'O', 'i4', 'S2'])})",
        f"{lines}r = np.{rng.choice(['zeros_like', 'ones_like', 'copy', 'atleast_2d', 'ravel', 'isfinite', 'nan_to_num', 'real', 'where', 'squeeze'])}(m)",
        f"{lines}r = np.full_like(m, 3)",
        f"{lines}r = m.astype({v.dtype(rng, ['i8', 'f8', 'f4', 'S5', 'O', '?', 'c16', 'i4,f8'])}{v.keywords(rng, copy=(0.4, 'False'))})",
        f"{lines}r = m.byteswap(), m.newbyteorder" if rng.random() < 0.1 else f"{lines}r = m.byteswap()",
        f"{lines}r = m.item()" if rng.random() < 0.5 else f"{lines}r = m.item(0)",
        "import copy, pickle\nr = [f(np.ma.masked) is np.ma.masked for f in (copy.copy, copy.deepcopy, lambda x: pickle.loads(pickle.dumps(x)), np.ma.asarray, np.ma.array)]",
        f"np.ma.masked.{rng.choice(['copy()', 'view()', 'shape', 'dtype', '__iadd__(3)', 'fill_value', 'mask', '__reduce__()[1:]', 'data', 'ravel()', 'tolist()', 'flags.writeable', 'sum()', 'other'])}",
        f"np.ma.masked{rng.choice(['[...] = 3', '.mask = False', '.shape = (1,)', '.flat[0] = 1', '.x = 3', '[()] = 0', ' += 5'])}".replace("np.ma.masked +=", "x = np.ma.masked\nx +="),
    ])  # fmt: skip


# Records ---------------------------------------------------------------------


# Texts for `fromtextfile` with arguments. NumPy reads forever if no line has a delimiter.
TEXTS = [
    ("a b\n1 2.5\n3 N/A\n", ""), ("one\ttwo\n1\t2\n", ""), ("one\ttwo\n1\t2\n", ", delimiter='\\t'"), ("A,B,C\n1,x,2\n4,y,\n", ", delimiter=','"),
    ("x,y # names\n1,2\n3,4,5\n\n6,7", ", delimiter=','"), ("a b % names\n% nothing\n-1 2e5\n", ", commentchar='%'"), ("\n\na b\n", ""),
]  # fmt: skip


def records(rng):
    """`numpy.ma.mrecords`, which is not imported together with `numpy.ma`."""
    n = rng.choice([1, 2, 3, 3, 4, 0])
    columns = [masked(rng, rng.choice(["i4", "f8", "S3", "?", "i8"]), (n,), 0.1) for _ in range(2)]
    names = v.keywords(rng, names=(0.6, rng.choice(["'a,b'", "['x', 'y']", "'a'", "'a,b,c'", "'a,a'"])), fill_value=(0.2, "(9, 9)"))
    kinds = v.keywords(rng, dtype=(0.3, rng.choice(["'i4,f8'", "[('a', int), ('b', 'S5')]"])), formats=(0.1, "'i4,f8'"))
    rows = str([(rng.randint(-9, 9), rng.randint(-9, 9) / 2) for _ in range(n)])
    make = rng.choice([
        f"records.fromarrays([{', '.join(columns)}]{names}{kinds if 'names' not in names else ''})",
        f"records.fromrecords({rows}{names}{v.keywords(rng, mask=(0.6, mask(rng, (n,), 'i4,f8')))})",
        f"np.ma.array({rows}, dtype='i4,f8'{v.keywords(rng, mask=(0.8, mask(rng, (n,), 'i4,f8')))}).view(records.mrecarray)",
        f"records.MaskedRecords({n}, dtype='i4,f8', buf=np.zeros({n}, 'i4,f8'), mask={mask(rng, (n,), 'i4,f8')})",
    ])  # fmt: skip
    name = rng.choice(["f0", "f1", "a", "b", "x"])
    value = rng.choice(["np.ma.masked", "1", "0", "[1] * len(r)", "None"])
    use = rng.choice([
        f"x = r.{name}", f"r.{name} = {value}", f"x = r[{name!r}]", f"r[{name!r}] = {value}", "x = r[0]", "x = r[:2]", "r[0] = np.ma.masked", "r[0] = (1, 2)",
        "x = repr(r), str(r)", "x = r._mask, r._fieldmask, r.mask, r.recordmask", "x = r.tolist()", "x = len(r), r.dtype", "x = r.copy()", "r.harden_mask()\nr.f0 = 5",
        "r.soften_mask()\nr.f0 = 5", "import pickle\nx = pickle.loads(pickle.dumps(r))", "x = records.addfield(r, np.arange(len(r)))", "x = records.addfield(r, r.f0, 'new')",
        "x = r.view(np.ndarray), r.view('i4,f8')", "x = r.filled()", "r._mask = [1] * len(r)", "r.mask = np.ma.masked", "x = r == r", "x = r[0].f0, r[0]._mask", "r.new = 5",
        "del r.f0", "x = r.flat[0]", "r.fill_value = (1, 2)", "x = r[[0]]", "x = r[r.f0 > 0]",
    ])  # fmt: skip
    if rng.random() < 0.1:
        text, extra = rng.choice(TEXTS)
        extra += v.keywords(rng, missingchar=(0.4, "'N/A'"), varnames=(0.2, "'u,v'"), vartypes=(0.2, "[int, float]"))
        make = f"records.fromtextfile(io.StringIO({text!r}){extra})"
    return f"import importlib, io\nrecords = importlib.import_module(np.__name__ + '.ma.mrecords')\nr = {make}\n{use}"


def case(rng):
    kinds = [creation, arithmetic, functions, reductions, unaware, arguments, own, indexing, shapes, parts, sorting, printing, copies, records]
    return rng.choices(kinds, [12, 20, 7, 15, 15, 8, 5, 20, 10, 5, 8, 6, 6, 5])[0](rng)
