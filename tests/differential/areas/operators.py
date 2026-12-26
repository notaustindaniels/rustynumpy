"""Python's operators with arrays on at least one side. ``scalars`` has those without.

Each of these functions makes code of one sort, which ``fuzz operators.NAME`` runs alone:

    binary          + - * / // % ** @ << >> & | ^ divmod
    inplace         += and so on
    comparison      == != < <= > >=, also of strings and structured arrays
    unary           - + ~ abs, and the conversions to Python's numbers
"""

import values as v

ARITHMETIC = ["+", "-", "*", "/", "//", "%", "**", "@", "<<", ">>", "&", "|", "^"]
COMPARISONS = ["==", "!=", "<", "<=", ">", ">="]
# Groups of dtypes that can be combined, more or less.
GROUPS = [
    v.NUMBERS,
    v.NUMBERS,
    v.NUMBERS,
    v.NUMBERS,
    [*v.TIMES, "m8[s]", "m8", "i8", "f8", "u2", "?"],
    ["O", "O", "i4", "f8", "U2"],
    [*v.STRINGS, "T", "T", "i8", "O"],
]
OBJECTS = [
    "None", "'ab'", "b'ab'", "[1, 2]", "(1,)", "[]", "object()", "{}", "slice(1)", "range(2)",
    "NotImplemented", "float", "__import__('fractions').Fraction(1, 3)",
    "__import__('decimal').Decimal('1.5')", "__import__('datetime').date(2000, 1, 1)",
    "__import__('datetime').timedelta(1, 2)",
]  # fmt: skip


def array(rng, group, shape, layout=0.6):
    return v.any_array(rng, rng.choice(group), shape, layout)


def other(rng, group, shape):
    """The second operand: an array, a number, a scalar or anything else."""
    chosen = rng.random()
    if chosen < 0.45:
        return array(rng, group, v.broadcastable(rng, shape))
    if chosen < 0.93:
        return v.number(rng) if rng.random() < 0.8 or group[0] == "?" else v.any_scalar(rng)
    return rng.choice(OBJECTS)


def group_of(rng):
    group = rng.choice(GROUPS)
    # Operands that often have the same dtype.
    return rng.sample(group, 2) if rng.random() < 0.5 else group


def binary(rng):
    group, shape = group_of(rng), v.shape(rng)
    operands = [array(rng, group, v.broadcastable(rng, shape)), other(rng, group, shape)]
    rng.shuffle(operands)
    a, b = operands
    if rng.random() < 0.06:
        return f"divmod({a}, {b})"
    if rng.random() < 0.01:
        return f"pow({a}, {b}, {rng.choice(['None', '3', 'np.array(3)'])})"
    operator = rng.choice(ARITHMETIC)
    if operator == "**" and rng.random() < 0.5:
        a = array(rng, group, shape)
        b = rng.choice(["2", "-1", "0.5", "3", "0", "1", "2.0", "-1.0", "-0.5", "True", "2+0j", "np.int8(2)"])
    if operator == "@":
        # Small integers, so that the order of the additions does not matter.
        a, b = (f"({text}).round(0) % 7" if text.startswith("np.array([") else text for text in (a, b))
    return f"({a}) {operator} ({b})"


def inplace(rng):
    group, shape = group_of(rng), v.shape(rng)
    a = array(rng, group, shape, layout=0.4)
    b = other(rng, group, shape) if rng.random() < 0.95 else "a"
    operator = rng.choice([o for o in ARITHMETIC if o != "@"])
    if operator == "**" and rng.random() < 0.5:
        b = rng.choice(["2", "-1", "0.5", "3", "0", "1", "2.0", "-1.0"])
    if rng.random() < 0.1:
        # The other way round: a scalar, number or list that becomes an array.
        a, b = b if b != "a" else "3", a
    return f"a = {a}\nb = a\na {operator}= {b}\na is b"


def comparison(rng):
    group, shape = group_of(rng), v.shape(rng)
    if rng.random() < 0.1:
        group = v.STRUCTS if rng.random() < 0.6 else [*v.STRUCTS, "V4", "V3", "i4", "O"]
        group = rng.sample(group, 2)
    operands = [array(rng, group, v.broadcastable(rng, shape)), other(rng, group, shape)]
    if rng.random() < 0.05:
        # Shapes that do not fit.
        operands[1] = array(rng, group, v.shape(rng))
    rng.shuffle(operands)
    return f"({operands[0]}) {rng.choice(COMPARISONS)} ({operands[1]})"


CONVERSIONS = """
    bool int float complex len round hash list str __import__('operator').index
""".split()


def unary(rng):
    group = group_of(rng)
    if rng.random() < 0.4:
        a = array(rng, group, rng.choice([(), (), (1,), (1, 1), (0,), (2,)]))
        return f"{rng.choice(CONVERSIONS)}({a})"
    a = array(rng, group, v.shape(rng))
    return rng.choice(["-({})", "+({})", "~({})", "abs({})", "-({})", "not ({})"]).format(a)


FAMILIES = {binary: 40, inplace: 25, comparison: 25, unary: 10}


def case(rng):
    return rng.choices(list(FAMILIES), list(FAMILIES.values()))[0](rng)
