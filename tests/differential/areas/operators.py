"""Python's operators with arrays on at least one side. ``scalars`` has those without.

Each of these functions makes code of one sort, which ``fuzz operators.NAME`` runs alone:

    binary          + - * / // % ** << >> & | ^ divmod
    product         @
    inplace         += and so on
    comparison      == != < <= > >=, also of strings and structured arrays
    unary           - + ~ abs, and the conversions to Python's numbers
    large           expressions with operands of 256 KiB, which can be overwritten by results
"""

import values as v

BITWISE = ["<<", ">>", "&", "|", "^"]
ARITHMETIC = ["+", "-", "*", "/", "//", "%", "**", *BITWISE]
COMPARISONS = ["==", "!=", "<", "<=", ">", ">="]
OBJECTS = [
    "None", "'ab'", "b'ab'", "[1, 2]", "(1,)", "[]", "object()", "{}", "slice(1)", "range(2)",
    "NotImplemented", "float", "__import__('fractions').Fraction(1, 3)",
    "__import__('decimal').Decimal('1.5')", "__import__('datetime').date(2000, 1, 1)",
    "__import__('datetime').timedelta(1, 2)",
]  # fmt: skip

DATES = [dtype for dtype in v.TIMES if dtype[0] == "M"]
DELTAS = [dtype for dtype in v.TIMES if dtype[0] == "m"]
REAL = [*v.INTEGERS, *v.FLOATS, "?"]
TEXT = [*v.STRINGS, "T", "T", "T"]
# Pairs of dtypes other than numbers that can be combined, by the operator.
TIMES = {
    "+": [(DATES, DELTAS), (DELTAS, DATES), (DELTAS, DELTAS), (DATES, v.INTEGERS), (DELTAS, v.INTEGERS)],
    "-": [(DATES, DATES), (DATES, DELTAS), (DELTAS, DELTAS), (DATES, v.INTEGERS), (DELTAS, v.INTEGERS)],
    "*": [(DELTAS, REAL), (REAL, DELTAS)],
    "/": [(DELTAS, DELTAS), (DELTAS, REAL)],
    "//": [(DELTAS, DELTAS), (DELTAS, REAL)],
    "%": [(DELTAS, DELTAS)],
}
STRINGS = {"+": [(TEXT, TEXT)], "*": [(TEXT, v.INTEGERS), (v.INTEGERS, TEXT)]}
OTHERS = ["O", *v.NUMBERS, *v.TIMES, *TEXT]


def dtypes_for(rng, operator):
    """The dtypes of two operands, with which the operator usually works."""
    chosen = rng.random()
    if chosen < 0.05:
        return rng.choices(OTHERS, k=2)
    if chosen < 0.12:
        return rng.choice([("O", "O"), ("O", rng.choice(v.NUMBERS)), (rng.choice(v.NUMBERS), "O")])
    if chosen < 0.32 and operator in TIMES:
        return [rng.choice(dtypes) for dtypes in rng.choice(TIMES[operator])]
    if chosen < 0.4 and operator in STRINGS:
        first, second = (rng.choice(dtypes) for dtypes in rng.choice(STRINGS[operator]))
        return first, (first if operator == "+" and rng.random() < 0.8 else second)
    return alike(rng, v.BOOL + v.INTEGERS if operator in BITWISE else v.NUMBERS)


def alike(rng, dtypes):
    """Two of the dtypes, often the same one."""
    first = rng.choice(dtypes)
    return first, (first if rng.random() < 0.4 else rng.choice(dtypes))


def operand(rng, dtype, shape):
    """An array, a number, a scalar or anything else."""
    chosen = rng.random()
    if chosen < 0.5:
        return v.any_array(rng, dtype, v.broadcastable(rng, shape))
    if chosen < 0.8:
        return v.number_like(rng, dtype)
    if chosen < 0.94:
        return v.number(rng)
    return v.any_scalar(rng) if chosen < 0.97 else rng.choice(OBJECTS)


def pair(rng, dtypes):
    """Two operands. One of them is an array."""
    shape = v.shape(rng)
    operands = [v.any_array(rng, dtypes[0], v.broadcastable(rng, shape)), operand(rng, dtypes[1], shape)]
    if rng.random() < 0.5:
        operands = [operand(rng, dtypes[0], shape), v.any_array(rng, dtypes[1], v.broadcastable(rng, shape))]
    return operands


POWERS = ["2", "-1", "0.5", "3", "0", "1", "2.0", "-1.0", "-0.5", "True", "2+0j", "np.int8(2)"]


def binary(rng):
    operator = rng.choice(ARITHMETIC)
    dtypes = dtypes_for(rng, operator)
    a, b = pair(rng, dtypes)
    if "O" in dtypes and operator in ["**", "<<"]:
        # Python's integers can have any size.
        a, b = (v.exponents(rng, shape) for shape in [v.shape(rng), ()])
    if operator == "**" and rng.random() < 0.5:
        a, b = v.any_array(rng, dtypes[0], v.shape(rng)), rng.choice(POWERS)
    if operator == "%" and rng.random() < 0.5:
        return f"divmod({a}, {b})"
    if operator == "**" and rng.random() < 0.05:
        return f"pow({a}, {b}, {rng.choice(['None', '3', 'np.array(3)'])})"
    return f"({a}) {operator} ({b})"


def product(rng):
    n, k, m = (rng.choice([0, 1, 1, 2, 2, 3, 3, 4, 5, 9]) for _ in range(3))
    loop = v.shape(rng, rng.choice([0, 0, 0, 1, 2]), 3)
    first = rng.choice([(k,), (*loop, n, k), (*loop, n, k)])
    second = rng.choice([(k,), (*v.broadcastable(rng, loop), k, m), (*v.broadcastable(rng, loop), k, m)])
    if rng.random() < 0.1:
        second = v.shape(rng)
    is_inplace = rng.random() < 0.2
    if is_inplace and rng.random() < 0.7:
        first, second = (*loop, n, k), (*v.broadcastable(rng, loop), k, k)
    dtypes = alike(rng, [*v.NUMBERS, "O"])
    a, b = (v.exact(rng, dtype, shape) for dtype, shape in zip(dtypes, (first, second)))
    if rng.random() < 0.05:
        b = rng.choice([*OBJECTS, "2", "np.int8(2)"])
    if is_inplace:
        return f"a = {a}\nb = a\na @= {b}\na is b  # ulps: 1"
    return f"({a}) @ ({b})  # ulps: 1"


def inplace(rng):
    operator = rng.choice(ARITHMETIC)
    dtypes = dtypes_for(rng, operator)
    if rng.random() < 0.5 and dtypes[0] not in DATES:
        dtypes = dtypes[:1] * 2
    shape = v.shape(rng)
    a = v.any_array(rng, dtypes[0], shape, layout=0.5, writeable=rng.random() < 0.95)
    b = operand(rng, dtypes[1], shape) if rng.random() < 0.95 else "a"
    if "O" in dtypes and operator in ["**", "<<"]:
        a, b = v.exponents(rng, shape), "2"
    if operator == "**" and rng.random() < 0.5:
        b = rng.choice(POWERS)
    if rng.random() < 0.05:
        # The other way round: a scalar, number or list that becomes an array.
        a, b = b if b != "a" else "3", a
    return f"a = {a}\nb = a\na {operator}= {b}\na is b"


def comparison(rng):
    dtypes = alike(rng, rng.choice([v.NUMBERS, v.NUMBERS, v.NUMBERS, DATES, DELTAS, v.STRINGS, ["O", "T"]]))
    chosen = rng.random()
    if chosen < 0.1:
        dtypes = rng.choices(v.STRUCTS if chosen < 0.05 else [*v.STRUCTS, "V4", "V3", "i4", "O"], k=2)
        dtypes = dtypes[:1] * 2 if rng.random() < 0.5 else dtypes
        a, b = (v.array(rng, dtype, v.shape(rng, 1)) for dtype in dtypes)
        return f"({a}) {rng.choice(COMPARISONS[:2] * 4 + COMPARISONS)} ({b})"
    if chosen < 0.2:
        dtypes = rng.choices(OTHERS, k=2)
    a, b = pair(rng, dtypes)
    if chosen > 0.97:
        # Shapes that do not fit.
        b = v.any_array(rng, dtypes[1], v.shape(rng))
    return f"({a}) {rng.choice(COMPARISONS)} ({b})"


CONVERSIONS = "bool int float complex len list str __import__('operator').index not".split()


def unary(rng):
    chosen = rng.random()
    dtype = rng.choice(OTHERS if chosen < 0.2 else [*v.NUMBERS, *DELTAS, "O"])
    if chosen < 0.02:
        return f"{rng.choice(['round', 'hash'])}({v.any_array(rng, dtype, ())})"
    if chosen < 0.4:
        a = v.any_array(rng, dtype, rng.choice([(), (), (), (1,), (1,), (1, 1), (0,), (2,)]))
        return f"{rng.choice(CONVERSIONS)}({a})"
    if chosen < 0.5:
        return f"~({v.any_array(rng, v.mostly(rng, v.BOOL + v.INTEGERS, OTHERS), v.shape(rng))})"
    return f"{rng.choice(['-', '-', '+', 'abs'])}({v.any_array(rng, dtype, v.shape(rng))})"


def large(rng):
    """Expressions with arrays that are just large enough for NumPy to reuse those without a name.

    ``abs`` is not among them. As a function it does not overwrite its argument in the port.
    """
    dtype = rng.choice(v.NUMBERS)
    n = 2**18 // int(dtype[1:] or 1) + rng.choice([-64, 0, 0, 0, 640])
    shape = rng.choice([(n,), (n // 64, 64), (64, n // 64), (8, n // 64, 8)])
    operators = ARITHMETIC if dtype[0] in "?iu" else [o for o in ARITHMETIC if o not in BITWISE]

    def array():
        same = rng.random() < 0.7
        text = f"(np.arange({n}) % {rng.choice([2, 100, 251])})"
        text += f".astype({v.swapped(rng, dtype if same else rng.choice(v.NUMBERS))!r})"
        return f"{text}.reshape({shape}, order={rng.choice('CCF')!r})"

    def operand(depth):
        if depth and rng.random() < 0.7:
            return f"({expression(depth - 1)})"
        return rng.choice("ab") + rng.choice(["", "", ".copy()", ".copy('K')", ".copy('K')"])

    def other(depth):
        chosen = rng.random()
        if chosen < 0.07:
            return v.number_like(rng, dtype)
        if chosen < 0.1:
            return rng.choice(["a[:1]", "a.view(Subclass)", f"np.array(2, {dtype!r}).view(Subclass)"])
        return operand(depth)

    def expression(depth):
        chosen = rng.random()
        if chosen < 0.12:
            return f"{rng.choice('-+~')}{operand(depth)}"
        if chosen < 0.22:
            return f"{operand(depth)} ** {rng.choice(['2', '2', '-1', '0.5', '3'])}"
        # At least one of the operands is an array.
        left, right = rng.sample([operand(depth), other(depth)], 2)
        return f"{left} {rng.choice(operators)} {right}"

    return f"a = {array()}\nb = {array()}\n{expression(rng.choice([1, 1, 2, 3]))}"


FAMILIES = {binary: 40, product: 5, inplace: 25, comparison: 20, unary: 10, large: 2}


def case(rng):
    return rng.choices(list(FAMILIES), list(FAMILIES.values()))[0](rng)
