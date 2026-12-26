"""Products of arrays: dot, inner, outer, matmul, tensordot, kron, cross, trace and so on.

Operands have every dtype, alone and mixed, and shapes that belong together, most of the
time. Matrices that BLAS multiplies have whole numbers, because the results depend on the
order of the operations otherwise. Other numbers are left to products with vectors.
"""

import itertools
import math
import re

import numpy

import values as v

DTYPES = v.NUMBERS * 4 + ["O"] * 8 + ["m8[s]", "M8[D]", "S3", "U2", "V4"]
CASTING = ["'no'", "'equiv'", "'safe'", "'same_kind'", "'unsafe'"]

OBJECTS = ["2", "-3", "1", "0", "2.5", "-0.5", "10**20", "True", "1j"]

# The core dimensions of generalized ufuncs.
GUFUNCS = {
    "matmul": ("mn", "np", "mp"),
    "vecdot": ("n", "n", ""),
    "matvec": ("mn", "n", "m"),
    "vecmat": ("n", "nm", "m"),
}


def objects(rng, shape, layout=0.6, wrong=0.06, numbers=OBJECTS):
    """An array of objects that one can calculate with, Python's numbers. Some of the arrays
    also have None."""
    has_none = rng.random() < wrong

    def number():
        return "None" if has_none and rng.random() < 0.3 else rng.choice(numbers)

    text = f"np.array({v.nested(rng, shape, number)}, dtype='O')"
    if 0 in shape:
        text = f"np.zeros({shape}, dtype='O')"
    return v.laid_out(rng, text, shape, layout)


def common_type(*dtypes):
    try:
        return numpy.result_type(*dtypes)
    except (TypeError, ValueError):
        return numpy.dtype("O")


def uses_blas(*dtypes):
    return common_type(*dtypes).char in "fdFD"


def some_use_blas(dtypes):
    """Whether BLAS multiplies some of several operands."""
    return any(uses_blas(*pair) for pair in itertools.combinations(dtypes, 2))


def types_of_operands(rng, count):
    """Dtypes, often the same ones."""
    if count == 0:
        return []
    first = rng.choice(DTYPES)
    types = [first] + [first if rng.random() < 0.5 else rng.choice(DTYPES) for _ in range(count - 1)]
    return [">" + t if rng.random() < 0.05 and t[0] in "iufcmM" else t for t in types]


def operands(rng, *shapes, types=None, **options):
    """Arrays with these shapes, now and then a list, a scalar or an instance of a subclass.
    See `numbers` for the options."""
    types = types or types_of_operands(rng, len(shapes))
    are_lists = [rng.random() < 0.04 and t.lstrip(">") in v.NUMBERS for t in types]
    result = numbers(rng, types, shapes, are_lists, **options)
    for i, (shape, is_list) in enumerate(zip(shapes, are_lists)):
        if is_list:
            result[i] += ".tolist()"
        elif rng.random() < 0.04:
            result[i] = v.subclass(rng, result[i], len(shape))
        elif not shape and rng.random() < 0.4 and types[i] != "O":
            result[i] += "[()]"
    return result


def numbers(rng, types, shapes, are_lists=None, uses_dot=True, largest=9, special=True, wrong=0.06):
    """Arrays for calculations.

    If they go to BLAS, they have whole numbers up to the largest one, and some may be
    `special`. That is not so if the calculation has nothing to do with dot (`uses_dot`).
    `wrong` is the probability of objects that are no numbers.
    """
    if not uses_dot:
        return [array(rng, *operand, wrong=wrong) for operand in zip(types, shapes)]
    if "V4" in types:
        # Products of bytes and integers can fail. See below.
        types = ["V4"] * len(types)
    are_lists = are_lists or [False] * len(types)
    possible = [types_of_list(t) if is_list else [t] for t, is_list in zip(types, are_lists)]
    exact = any(uses_blas(*combination) for combination in itertools.product(*possible))
    # What becomes of other numbers depends on the order in which BLAS adds them. This is
    # also so for infinities and NaN together, and for complex numbers.
    choices = [[], [], [], [], ["np.nan", "-0.0"], ["np.inf", "-np.inf", "-0.0"]]
    special = rng.choice(choices) if special and common_type(*types).kind != "c" else []
    has_times = any(t.lstrip(">")[0] in "mM" for t in types)
    result = []
    for dtype, shape in zip(types, shapes):
        if exact and dtype != "O":
            text = v.whole(rng, dtype, shape, largest=largest, special=special)
        elif dtype == "O" and has_times:
            # Products that work. After one that fails, NumPy goes on with the exception set,
            # and some methods of `timedelta` or `bytes` take it for their own.
            text = objects(rng, shape, wrong=0, numbers=["2", "-3", "1", "0"])
        else:
            text = array(rng, dtype, shape, wrong=wrong)
        result.append(text)
    return result


def array(rng, dtype, shape, layout=0.6, wrong=0.06):
    """An array with any numbers."""
    if dtype == "O":
        return objects(rng, shape, layout, wrong)
    return v.array(rng, dtype, shape, layout)


def types_of_list(dtype):
    """The dtypes that NumPy may find for a list with the elements of an array."""
    if dtype.endswith("u8"):
        return ["i8", "u8"]
    return [{"i": "i8", "u": "i8", "f": "f8", "c": "c16"}.get(dtype.lstrip("<>")[0], dtype)]


def length(rng):
    return rng.choice([1, 2, 2, 3, 3, 4, 5, rng.choice([0, 6, 8, 9, 17])])


def damaged(rng, *shapes):
    """The shapes, but rarely with a wrong length or number of dimensions."""
    if rng.random() > 0.07:
        return shapes
    shapes = list(map(list, shapes))
    shape = rng.choice(shapes)
    at = rng.randint(0, len(shape))
    if rng.random() < 0.5 and at < len(shape):
        shape[at] += rng.choice([1, 2])
    elif rng.random() < 0.5:
        shape.insert(at, length(rng))
    else:
        del shape[at : at + 1]
    return tuple(map(tuple, shapes))


def with_output(rng, text, shape, types, others=DTYPES):
    """A call without its last bracket, maybe completed with an array for the result, most of
    the time of the common type of the operands."""
    if rng.random() > 0.15:
        return text + ")"
    if rng.random() < 0.1:
        shape = damaged(rng, damaged(rng, shape)[0])[0]
    dtype = common_type(*types)
    dtype = dtype.str if dtype.kind in "iufc" and rng.random() < 0.8 else rng.choice(others)
    out = v.whole(rng, dtype, shape, 0.2)
    if rng.random() < 0.03:
        out = rng.choice(["None", "[1, 2]", "3", f"({out},)"])
    return f"out = {out}\nresult = {text}, out=out)\nresult is out"


def dot(rng):
    """dot, inner and vdot, as functions and as a method."""
    name = rng.choice(["dot", "dot", "dot", "inner", "vdot"])
    n = length(rng)
    a = v.shape(rng, rng.choice([0, 0, 1, 1, 1, 2, 2]), 3) + (n,)
    if name == "dot":
        columns = v.shape(rng, rng.choice([0, 1, 1]), 5)
        b = columns and v.shape(rng, rng.choice([0, 0, 1]), 3)
        b = b + (n,) + columns
        shape = a[:-1] + b[: -len(columns) - 1] + columns
    elif name == "inner":
        b = v.shape(rng, rng.choice([0, 0, 1, 1, 2]), 3) + (n,)
        shape = a[:-1] + b[:-1]
    else:
        b, shape = rng.choice([a, a, (math.prod(a),), a[::-1]]), ()
    if rng.random() < 0.12:
        scalar = rng.randrange(2)
        shape = (a, b)[1 - scalar]
        a, b = ((), b) if scalar == 0 else (a, ())
    types = types_of_operands(rng, 2)
    if name != "dot" and not numpy.can_cast(types[0], common_type(*types)):
        # NumPy releases the common dtype twice if it cannot convert the first operand.
        types.reverse()
    x, y = operands(rng, *damaged(rng, a, b), types=types)
    if name != "dot":
        return f"np.{name}({x}, {y})"
    if rng.random() < 0.3 and "tolist" not in x and "[()]" not in x:
        return with_output(rng, f"{x}.dot({y}", shape, types)
    return with_output(rng, f"np.dot({x}, {y}", shape, types)


def large_product(rng):
    """Matrices and vectors that are longer than the blocks of the kernels."""
    m, n, p = (rng.choice([1, 7, 8, 9, 15, 16, 17, 24, 31, 33, 40]) for _ in range(3))
    dtype = rng.choice(v.NUMBERS)
    a = v.whole(rng, dtype, (m, n))
    b = v.whole(rng, dtype, rng.choice([(n, p), (n, p), (n,)]))
    if rng.random() < 0.2:
        # A matrix times its own transpose.
        return f"a = {a}\n{rng.choice(['a @ a.T', 'a.T @ a', 'np.dot(a, a.T)', 'np.inner(a, a)'])}"
    if rng.random() < 0.1:
        n = rng.choice([100, 1000])
        a, b = (v.whole(rng, dtype, (n,)) for _ in range(2))
        return f"np.{rng.choice(['dot', 'vdot', 'inner', 'vecdot'])}({a}, {b})"
    return rng.choice([f"np.dot({a}, {b})", f"{a} @ {b}"])


def product_with_vector(rng):
    """Products with vectors of any numbers. The port adds in the order of OpenBLAS, so that
    the results are the same to the last bit."""
    dtype = rng.choice(["f4", "f8", "c8", "c16"])
    m, n = (rng.choice([*range(1, 18), 23, 31, 32, 33, 47, 48, 65, 100]) for _ in range(2))
    x = v.fractions(rng, dtype, (n,))
    chosen = rng.randrange(3)
    if chosen == 0:
        y = v.fractions(rng, dtype, (n,))
        return f"np.{rng.choice(['dot', 'vdot', 'inner', 'vecdot', 'matmul'])}({x}, {y})"
    a = v.fractions(rng, dtype, (m, n) if chosen == 1 else (n, m))
    if rng.random() < 0.1:
        a = v.fractions(rng, dtype, (2, m, n) if chosen == 1 else (2, n, m))
    if chosen == 1:
        return rng.choice([f"np.dot({a}, {x})", f"np.inner({a}, {x})", f"{a} @ {x}", f"np.matvec({a}, {x})"])
    # The conjugate of a vector is multiplied like a matrix, for which the order is free.
    vecmat = "vecmat" if dtype[0] == "f" else "matmul"
    return rng.choice([f"np.dot({x}, {a})", f"{x} @ {a}", f"np.{vecmat}({x}, {a})"])


def gufunc_shapes(rng, name):
    """Shapes for the operands and the result of a generalized ufunc, and the number of axes
    in front of the core dimensions."""
    lengths = {c: length(rng) for c in "mnp"}
    batch = v.shape(rng, rng.choice([0, 0, 0, 1, 1, 2]), 3)
    cores = list(GUFUNCS[name])
    if name == "matmul":
        # One-dimensional operands count as rows and columns.
        if rng.random() < 0.15:
            cores[0], cores[2] = "n", cores[2].replace("m", "")
        if rng.random() < 0.15:
            cores[1], cores[2] = "n", cores[2].replace("p", "")
    shapes = [v.broadcastable(rng, batch), v.broadcastable(rng, batch)]
    shapes.append(numpy.broadcast_shapes(*shapes))
    cores = [tuple(lengths[c] for c in core) for core in cores]
    return [outer + core for outer, core in zip(shapes, cores)], list(map(len, cores))


def moved_axes(rng, text, ndim, count):
    """The array with its last axes somewhere else, and where they are."""
    axes = tuple(rng.sample(range(ndim), count))
    axes = tuple(axis - ndim if rng.random() < 0.3 else axis for axis in axes)
    return f"np.moveaxis({text}, {tuple(range(-count, 0))}, {axes})", axes


def gufunc(rng):
    """matmul, vecdot, matvec and vecmat with the arguments of generalized ufuncs."""
    name = rng.choice(["matmul", "matmul", "matmul", "vecdot", "matvec", "vecmat"])
    (a, b, shape), cores = gufunc_shapes(rng, name)
    a_shape, b_shape = damaged(rng, a, b)
    types = types_of_operands(rng, 2)
    if "O" in types:
        # If the first term of an element fails, NumPy releases the previous element of the
        # result, which it has already stored. So only the very first one may fail.
        types = [t if t in v.NUMBERS else "O" for t in types]
        if rng.random() < 0.05:
            matrix = [[rng.choice([None, "a", 1]), 1], [1, 2]]
            stack = [matrix, [[rng.choice([None, "a", 1]), 1], [1, 2]]]
            return f"np.{name}({rng.choice([matrix, stack])}, np.array([[1, 2], [3, 4]], dtype='O'))"
    x, y = operands(rng, a_shape, b_shape, types=types, wrong=0)
    intact = (a_shape, b_shape) == (a, b)
    chosen = rng.random()
    if name == "matmul" and chosen < 0.35:
        return rng.choice([f"{x} @ {y}", f"{x} @ {y}", f"np.linalg.matmul({x}, {y})"])
    if name == "matmul" and chosen < 0.4:
        return f"a = {x}\na @= {y}"
    if name == "vecdot" and chosen < 0.3:
        axis = rng.choice([-1, -1, 0, 1, -2])
        return f"np.{rng.choice(['', 'linalg.'])}vecdot({x}, {y}, axis={axis})"

    options = ""
    if intact and chosen > 0.85:
        x, axes_x = moved_axes(rng, x, len(a), cores[0])
        y, axes_y = moved_axes(rng, y, len(b), cores[1])
        axes = [axes_x, axes_y]
        if cores[2] or rng.random() < 0.5:
            axes.append(tuple(rng.sample(range(len(shape)), cores[2])))
        options += f", axes={axes}"
    elif rng.random() < 0.05:
        options += f", axes={rng.choice(['[0, 1]', '[(0, 1)] * 3', '[(-2, -1), (-2, -1), (0, 0)]', '3', '[(5, 0), (0, 1), (0, 1)]'])}"
    elif rng.random() < 0.05:
        options += f", axis={rng.choice([0, -1, 2, 'None', '(0,)'])}"
    options += v.keywords(
        rng,
        dtype=(0.12, v.dtype(rng, v.NUMBERS + ["O"], swapped=0)),
        casting=(0.12, rng.choice(CASTING)),
        order=(0.1, repr(rng.choice("CFKA"))),
        keepdims=(0.2 if name == "vecdot" else 0.03, rng.choice(["True", "False"])),
        subok=(0.05, "False"),
        where=(0.02, "True"),
        signature=(0.05, rng.choice(["'dd->d'", "'ll->l'", "'OO->O'", "('f8', None, None)", "'d'"])),
    )
    if "dtype" in options or "signature" in options or "casting" in options:
        # Sums of numbers that were converted need not be exact any more.
        x, y = (v.whole(rng, rng.choice(v.NUMBERS), s) for s in (a_shape, b_shape))
        options = options if "axes=" not in options else ""
    if "keepdims=True" in options and name == "vecdot":
        shape = shape + (1,)
    if name == "vecmat" and re.search(r"c8|c16|\dj", x + y + options):
        # NumPy does not notice if the output is not contiguous, and writes somewhere else.
        return f"np.vecmat({x}, {y})"
    return with_output(rng, f"np.{name}({x}, {y}{options}", shape, types)


def overlap(rng):
    """Products whose result goes to one of the operands."""
    n = length(rng)
    shape = rng.choice([(n, n), (2, n, n)])
    a = v.whole(rng, rng.choice(v.NUMBERS + ["O"]), shape, 0.2)
    text = f"a = np.array({a})\n"
    a, b = rng.choice([("a", "a"), ("a", "a.mT"), ("a[..., ::-1, :]", "a"), ("a.mT", "a")])
    out = rng.choice(["a", "a", "a.mT", "a[..., ::-1]"])
    call = "dot" if len(shape) == 2 and rng.random() < 0.5 else "matmul"
    return text + f"result = np.{call}({a}, {b}, out={out})"


def tensordot(rng):
    count = rng.choice([0, 1, 1, 1, 2, 2, 3])
    common = v.shape(rng, count, 3)
    free = [v.shape(rng, rng.choice([0, 1, 1, 2]), 3) for _ in range(2)]
    prefix = rng.choice(["", "", "", "linalg."])
    if rng.random() < 0.35:
        a, b = operands(rng, *damaged(rng, free[0] + common, common + free[1]))
        axes = count if rng.random() < 0.9 else rng.choice([-1, 5, "1.0", "None", "'a'"])
        if axes == 2 and rng.random() < 0.5:
            return f"np.{prefix}tensordot({a}, {b})"
        return f"np.{prefix}tensordot({a}, {b}, axes={axes})"
    shapes, axes = [], []
    for part in free:
        ndim = count + len(part)
        places = rng.sample(range(ndim), count)
        shape = iter(part)
        shapes.append(tuple(common[places.index(i)] if i in places else next(shape) for i in range(ndim)))
        axes.append([i - ndim if rng.random() < 0.2 else i for i in places])
    if rng.random() < 0.06:
        axes[0].append(rng.choice([0, 1, 7, -7]))
    if count == 1 and rng.random() < 0.5:
        axes = [axes[0][0], axes[1][0]]
    axes = tuple(axes) if rng.random() < 0.5 else axes
    a, b = operands(rng, *damaged(rng, *shapes))
    return f"np.{prefix}tensordot({a}, {b}, axes={axes})"


def outer_and_kron(rng):
    if rng.random() < 0.5:
        a, b = operands(rng, *(v.shape(rng, rng.choice([0, 1, 1, 2, 3]), 3) for _ in range(2)), uses_dot=False)
        return f"np.kron({a}, {b})"
    if rng.random() < 0.4:
        a, b = operands(rng, *(v.shape(rng, rng.choice([1, 1, 1, 1, 1, 0, 2]), 3) for _ in range(2)), uses_dot=False)
        return f"np.linalg.outer({a}, {b})"
    shapes = [v.shape(rng, rng.choice([0, 1, 1, 1, 2]), 3) for _ in range(2)]
    types = types_of_operands(rng, 2)
    a, b = operands(rng, *shapes, types=types, uses_dot=False)
    return with_output(rng, f"np.outer({a}, {b}", tuple(map(math.prod, shapes)), types)


def cross(rng):
    batch = v.shape(rng, rng.choice([0, 1, 1, 2]), 3)
    a, b = (v.broadcastable(rng, batch) + (rng.choice([3] * 25 + [2, 1, 4, 0]),) for _ in range(2))
    x, y = operands(rng, a, b, uses_dot=False)
    chosen = rng.random()
    if chosen < 0.4:
        options = v.keywords(rng, axis=(0.3, rng.choice([-1, 0, 1, -2, 3])))
        return f"np.{rng.choice(['', 'linalg.'])}cross({x}, {y}{options})"
    options = []
    for name, ndim in [("axisa", len(a)), ("axisb", len(b)), ("axisc", len(batch) + 1)]:
        axis = rng.randrange(-ndim, ndim) if rng.random() < 0.95 else 4
        if name == "axisa" and rng.random() < 0.8:
            x = f"np.moveaxis({x}, -1, {axis})"
        if name == "axisb" and rng.random() < 0.8:
            y = f"np.moveaxis({y}, -1, {axis})"
        options.append(f"{name}={axis}")
    return f"np.cross({x}, {y}, {', '.join(options)})"


def trace(rng):
    """trace and diagonal, as functions and as methods."""
    ndim = rng.choice([2, 2, 2, 2, 3, 3, 4, rng.choice([0, 1, 2])])
    shape = v.shape(rng, ndim, 4)
    name = rng.choice(["trace", "trace", "diagonal"])
    dtype = rng.choice(DTYPES)
    a = array(rng, dtype, shape)
    if rng.random() < 0.05:
        a = v.subclass(rng, a, ndim)
    offset = rng.choice([0, 0, 0, 1, -1, 2, -5, 9])
    # The dtype of the sum.
    of_sum = rng.choice(v.NUMBERS + ["O"]) if rng.random() < 0.3 and name == "trace" else None
    if rng.random() < 0.2:
        options = v.keywords(rng, offset=(0.5, offset), dtype=(of_sum is not None, repr(of_sum)))
        return f"np.linalg.{name}({a}{options})"
    axes = range(-ndim - 1, ndim + 1) if rng.random() < 0.05 else range(ndim)
    first, second = rng.sample(axes, 2) if len(axes) > 1 else (0, 1)
    options = v.keywords(rng, offset=(0.4, offset))
    if rng.random() < 0.4:
        options += f", axis1={first}, axis2={second}"
    elif rng.random() < 0.05:
        options += f", axis1={first}"
    options += v.keywords(rng, dtype=(of_sum is not None, repr(of_sum)))
    call = f"{a}.{name}(" if rng.random() < 0.5 else f"np.{name}({a}"
    text = (call + options).replace("(, ", "(")
    if name == "diagonal" or text.endswith("("):
        return text + ")"
    result = shape[2:] if "axis" not in options else v.shape(rng, max(ndim - 2, 0), 4)
    # If only the output has objects, NumPy releases memory that does not belong to one.
    of_sum = of_sum or dtype
    others = [t for t in DTYPES if t != "O" or of_sum == "O"]
    return with_output(rng, text, result, [of_sum], others)


def multi_dot(rng):
    count = rng.choice([2, 3, 3, 4, 5, rng.choice([0, 1, 6])])
    lengths = [rng.choice([1, 2, 2, 3, 3, 4, 5, rng.choice([0, 6])]) for _ in range(count + 1)]
    shapes = [(m, n) for m, n in zip(lengths, lengths[1:])]
    shape = [lengths[0], lengths[-1]]
    if count and rng.random() < 0.3:
        shapes[0], shape[0] = shapes[0][1:], None
    if count > 1 and rng.random() < 0.3:
        shapes[-1], shape[1] = shapes[-1][:1], None
    types = types_of_operands(rng, count)
    if some_use_blas(types):
        types = [t if t in v.NUMBERS else "f8" for t in types]
    shapes = damaged(rng, *shapes) if shapes else []
    arrays = operands(rng, *shapes, types=types, largest=2, special=False)
    shape = tuple(n for n in shape if n is not None)
    return with_output(rng, f"np.linalg.multi_dot([{', '.join(arrays)}]", shape, types)


def matrix_power(rng):
    n = rng.choice([0, 1, 2, 2, 3])
    shape = v.shape(rng, rng.choice([0, 0, 0, 1]), 3) + (n, n)
    # Even the 11th power can be exact with small numbers.
    [matrix] = operands(rng, *damaged(rng, shape), largest=1, special=False)
    power = rng.choice([0, 1, 2, 3, 4, 5, 6, 8, 11, "np.int8(3)", "True"])
    if rng.random() < 0.06:
        power = rng.choice(["1.5", "2.0", "None", "np.array([2])", "np.array(2)", "'2'"])
    return f"np.linalg.matrix_power({matrix}, {power})"


def matrix_class(rng):
    """The operators of np.matrix, which stand for products and powers of matrices."""
    if rng.random() < 0.3:
        n = length(rng)
        (a,) = operands(rng, *damaged(rng, (n, n)), special=False)
        return f"np.asmatrix({a}) ** {rng.choice([0, 1, 2, 3, 3, 1.5, 'None'])}"
    m, n, p = (length(rng) for _ in range(3))
    a, b = operands(rng, *damaged(rng, (m, n), (n, p)), special=False)
    return rng.choice([
        f"np.asmatrix({a}) * {b}",
        f"{a} * np.asmatrix({b})",
        f"a = np.asmatrix({a})\na *= {b}",
    ])


def matrix_transpose(rng):
    a = v.array(rng, rng.choice(DTYPES), v.shape(rng))
    return rng.choice([f"np.linalg.matrix_transpose({a})", f"np.matrix_transpose({a})", f"{a}.mT"])


CASES = [
    (dot, 20),
    (gufunc, 30),
    (large_product, 6),
    (product_with_vector, 8),
    (overlap, 4),
    (tensordot, 10),
    (multi_dot, 5),
    (matrix_power, 5),
    (matrix_class, 4),
    (outer_and_kron, 8),
    (cross, 6),
    (trace, 8),
    (matrix_transpose, 1),
]


def case(rng):
    functions, weights = zip(*CASES)
    text = rng.choices(functions, weights)[0](rng)
    if "vecmat" in text and re.search(r"c8|c16|\dj", text):
        # It depends on the kernel of BLAS which zeros are negative in products of matrices
        # of which it conjugates one.
        text += "  # ulps: 1"
    return text
