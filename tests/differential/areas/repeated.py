"""Simple operations with small arrays, one after another.

The extension takes short cuts for them, but not the first time. Outputs often share memory with
the operands, in ways that must not change the results.

Each of these functions makes code of one sort, which ``fuzz repeated.NAME`` runs alone:

    functions    ufuncs with or without an output, and in-place operators
    parts        elements and views, for integers, slices, None and an ellipsis
"""

import values as v

UNARY = """
    negative positive absolute sign sqrt square reciprocal conjugate isnan isfinite signbit
    logical_not invert rint floor trunc spacing fabs
""".split()
BINARY = """
    add add subtract multiply divide floor_divide remainder fmod power maximum minimum fmax fmin
    less less_equal equal not_equal greater logical_and logical_xor bitwise_and bitwise_or
    left_shift right_shift copysign nextafter heaviside gcd
""".split()
INPLACE = "iadd isub imul itruediv ifloordiv imod ipow iand ior ixor".split()
DTYPES = ["f8", "f8", "f8", "i8", "i8", "f4", "f4", "i4", "u1", "?", "c16", "f2", "u8", "c8", ">f8", ">i4", "O"]


def functions(rng):
    dtype = rng.choice(DTYPES)
    shape = rng.choice([(n,) for n in (0, 1, 2, 3, 3, 4, 5, 8, 9, 17)] + [(2, 3), (3, 1), (1, 4), (2, 2, 2)])
    size = 1
    for n in shape:
        size *= n
    length = 2 * size + 3
    lines = [f"m = {v.array(rng, dtype, (length,), 0, writeable=True)}"]
    first = part(rng, shape, size, length)
    a = first if rng.random() < 0.8 else other(rng, shape)
    is_binary = rng.random() < 0.8
    operands = [a]
    if is_binary:
        chosen = rng.random()
        if chosen < 0.15:
            b = a
        elif chosen < 0.45:
            b = part(rng, shape, size, length)
        elif chosen < 0.6:
            b = other(rng, shape)
        elif chosen < 0.65:
            b = part(rng, (1,), 1, length)
        else:
            b = rng.choice([v.number_like(rng, dtype), v.number_like(rng, dtype), v.number(rng)])
        operands.append(b)
        if rng.random() < 0.15:
            operands.reverse()
    names = ["a", "b"][: len(operands)]
    lines += [f"{name} = {operand}" for name, operand in zip(names, operands)]

    chosen = rng.random()
    if is_binary and chosen < 0.35:
        call = f"attempt(__import__('operator').{rng.choice(INPLACE)}, a, b)"
        target = "a"
    else:
        output = ""
        if chosen < 0.8:
            target = rng.choice(
                ["a", first, part(rng, shape, size, length), part(rng, shape, size, length), other(rng, shape)]
            )
            lines.append(f"o = {target}")
            output = ", out=o" if rng.random() < 0.7 else ", o"
        target = "o" if output else None
        name = rng.choice(BINARY if is_binary else UNARY)
        call = f"attempt(np.{name}, {', '.join(names)}{output})"
    lines += [f"r = {call}"] * rng.choice([1, 2, 2, 2, 3])
    lines.append(f"r is {target}" if target else "r")
    return "\n".join(lines)


def part(rng, shape, size, length):
    """Elements of `m`, which has more than twice as many, in a certain shape."""
    step = rng.choice([1, 1, 1, 1, 2, -1, -2])
    reach = (size - 1) * abs(step) + 1 if size else 0
    start = rng.randint(0, length - reach)
    if step < 0:
        start = min(start + reach - 1, length - 1)
        stop = start + size * step
        text = f"m[{start}:{stop if stop >= 0 else ''}:{step}]" if size else "m[0:0]"
    else:
        text = f"m[{start}:{start + reach}:{step}]" if step > 1 else f"m[{start}:{start + reach}]"
    if len(shape) > 1:
        text += f".reshape({shape})" if rng.random() < 0.8 else f".reshape({shape[::-1]}).T"
    return text


def other(rng, shape):
    """An array of the shape with memory of its own."""
    return v.array(rng, rng.choice(DTYPES), shape, rng.choice([0, 0, 0.6]), writeable=True)


def parts(rng):
    shape = v.shape(rng)
    dtype = rng.choice([*DTYPES, *v.TIMES, *v.STRINGS, "T", *v.STRUCTS])
    lines = [f"a = {v.any_array(rng, dtype, shape, writeable=True)}"]
    if rng.random() < 0.1:
        lines.append(f"a = {v.subclass(rng, 'a', len(shape))}")
    for name in "xyz"[: rng.randint(1, 3)]:
        index = subscript(rng, shape)
        if rng.random() < 0.6:
            lines.append(f"{name} = attempt(lambda: a[{index}])")
        else:
            value = rng.choice(["a", f"a[{subscript(rng, shape)}]", v.number(rng), v.element(rng, dtype)])
            lines.append(f"{name} = attempt(lambda: a.__setitem__(np.s_[{index}], {value}))")
    return "\n".join(lines)


def subscript(rng, shape):
    """An index of integers, slices, None and an ellipsis, with few mistakes."""
    items = []
    count = rng.choice([len(shape)] * 3 + [*range(len(shape) + 1)])
    if rng.random() < 0.04:
        count += 1
    for axis in range(count):
        n = shape[axis] if axis < len(shape) else 3
        if rng.random() < 0.5 and n:
            items.append(str(rng.randint(-n, n - 1) if rng.random() < 0.97 else rng.choice([n, -n - 1, 2**63])))
        else:
            items.append(bounds(rng, n))
    while rng.random() < 0.2:
        items.insert(rng.randint(0, len(items)), "None")
    if rng.random() < 0.25:
        items.insert(rng.randint(0, len(items)), "...")
    if rng.random() < 0.04:
        items.insert(rng.randint(0, len(items)), rng.choice(["...", "True", "[0]", "np.int64(0)", "slice('a')"]))
    if len(items) == 1 and rng.random() < 0.8:
        return items[0]
    return ", ".join(items) + ("," if len(items) == 1 else "") if items else "()"


def bounds(rng, n):
    """A slice of an axis."""
    def bound():
        if rng.random() < 0.4:
            return ""
        return str(rng.randint(-n - 2, n + 2) if rng.random() < 0.95 else rng.choice([2**63, -(2**70), 2**62]))

    step = rng.choice(["", "", "", "1", "2", "-1", "-1", "-2", "3", str(2**63 - 1), str(-(2**63)), "0"][: rng.choice([9, 9, 12])])
    return f"{bound()}:{bound()}" + (f":{step}" if step else "")


def case(rng):
    return rng.choice([functions, functions, parts])(rng)
