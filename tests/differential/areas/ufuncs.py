"""Elementwise functions with numbers, and their reductions."""

import values as v

UNARY = """
    negative positive absolute sign rint conjugate square sqrt reciprocal invert logical_not
    isfinite isinf isnan signbit floor ceil trunc fabs bitwise_count exp exp2 expm1 log log2 log10
    log1p cbrt sin cos tan arcsin arccos arctan sinh cosh tanh arcsinh arccosh arctanh degrees
    radians spacing modf frexp real imag
""".split()
BINARY = """
    add subtract multiply divide floor_divide remainder fmod power float_power divmod maximum
    minimum fmax fmin equal not_equal less less_equal greater greater_equal logical_and logical_or
    logical_xor bitwise_and bitwise_or bitwise_xor left_shift right_shift arctan2 hypot copysign
    nextafter logaddexp logaddexp2 heaviside gcd lcm ldexp
""".split()
REDUCIBLE = """
    add multiply maximum minimum fmax fmin logical_and logical_or logical_xor bitwise_and
    bitwise_or bitwise_xor subtract divide power hypot gcd lcm logaddexp equal arctan2
""".split()
CASTING = ["'no'", "'equiv'", "'safe'", "'same_kind'", "'unsafe'"]


def operand(rng, shape, dtypes=v.NUMBERS):
    if rng.random() < 0.15:
        return v.number(rng)
    dtype = rng.choice(dtypes)
    if rng.random() < 0.08 and dtype != "?":
        dtype = ">" + dtype
    return v.array(rng, dtype, shape)


def options(rng, shape):
    where = v.array(rng, "?", v.broadcastable(rng, shape), 0.2)
    text = v.keywords(
        rng,
        out=(0.15, "out"),
        dtype=(0.12, v.dtype(rng, swapped=0)),
        casting=(0.12, rng.choice(CASTING)),
        order=(0.08, repr(rng.choice("CFKA"))),
    )
    if rng.random() < 0.12:
        # Without `out`, the other elements would be whatever was in the memory.
        text = text.replace(", out=out", "") + f", out=out, where={where}"
    return text


def result(rng, shape):
    """The array for `out=`."""
    return f"out = {v.array(rng, rng.choice(v.NUMBERS), shape)}\n"


def case(rng):
    chosen = rng.random()
    shape = v.shape(rng)
    if chosen < 0.3:
        name = rng.choice(UNARY)
        text = f"np.{name}({operand(rng, shape)}{options(rng, shape)})"
    elif chosen < 0.65:
        name = rng.choice(BINARY)
        a = operand(rng, v.broadcastable(rng, shape))
        b = operand(rng, v.broadcastable(rng, shape))
        text = f"np.{name}({a}, {b}{options(rng, shape)})"
    elif chosen < 0.72:
        a, b = (operand(rng, v.shape(rng, rng.randint(0, 2), 3)) for _ in range(2))
        return f"np.{rng.choice(BINARY)}.outer({a}, {b})"
    elif chosen < 0.9:
        name = rng.choice(REDUCIBLE)
        method = rng.choice(["reduce", "reduce", "accumulate"])
        several = 0.3 if method == "reduce" else 0
        text = f"np.{name}.{method}({operand(rng, shape)}, axis={v.axis(rng, len(shape), several=several)}"
        text += v.keywords(rng, dtype=(0.2, v.dtype(rng, swapped=0)))
        if method == "reduce":
            where = v.array(rng, "?", v.broadcastable(rng, shape), 0.2)
            text += v.keywords(
                rng, keepdims=(0.3, "True"), initial=(0.2, v.number(rng)), where=(0.1, where)
            )
        text += ")"
    else:
        shape = v.shape(rng, 1)
        n = shape[0]
        indices = [rng.randint(-n, n - 1) for _ in range(rng.randint(0, 6))] if n else []
        a = v.array(rng, rng.choice(v.NUMBERS), shape)
        if rng.random() < 0.5:
            b = operand(rng, (len(indices),))
            return f"a = {a}\nnp.{rng.choice(BINARY)}.at(a, {indices}, {b})"
        text = f"np.{rng.choice(REDUCIBLE)}.reduceat({a}, np.array({indices}, dtype=int)"
        return text + v.keywords(rng, dtype=(0.2, v.dtype(rng, swapped=0))) + ")"
    # Vector loops and scalar ones round some functions differently, but both packages
    # have to choose the same.
    return (result(rng, shape) if "out=out" in text else "") + text
