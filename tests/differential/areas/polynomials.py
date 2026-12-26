"""Polynomials: np.poly1d and the functions around it, and everything in np.polynomial.

Coefficients are mostly small whole numbers, so that products are exact. Where the results
of eigenvalue problems and least squares are part of it, they are compared with a tolerance.
"""

import numpy

import values as v

# The modules of np.polynomial with the prefix of their functions and their class.
FAMILIES = [
    ("polynomial", "poly", "Polynomial"),
    ("chebyshev", "cheb", "Chebyshev"),
    ("legendre", "leg", "Legendre"),
    ("laguerre", "lag", "Laguerre"),
    ("hermite", "herm", "Hermite"),
    ("hermite_e", "herme", "HermiteE"),
]
CLOSE = "  # close: 1e-8"
SCALARS = ["2", "-1", "0", "1", "3", "0.5", "2j", "np.float32(2)", "np.int8(3)", "np.float64(4)", "True"]


def roots(call):
    """Roots in an order that does not depend on rounding, also if their real parts are equal."""
    return f"r = {call}\nr = r[np.lexsort((r.imag, r.real.round(6)))]{CLOSE}"


def coefficients(rng, largest=5, wrong=0.04):
    """A few coefficients as a list or as an array of any dtype."""
    if rng.random() < wrong:
        return rng.choice(["[]", "2", "[[1, 2], [3, 4]]", "'ab'", "None", "np.zeros(3)", "np.float64(3)",
                           "np.array(['a'])", "[1, None]", "[np.nan, 1]", "np.zeros((2, 0))", "[True]"])  # fmt: skip
    length = rng.randint(1, largest)
    chosen = rng.random()
    if chosen < 0.4:
        numbers = [rng.randint(-9, 9) for _ in range(length)]
        if rng.random() < 0.25:
            numbers[rng.choice([0, -1])] = 0
        return str(numbers)
    if chosen < 0.5:
        return str([rng.choice([0.5, -1.25, 0.0, 2.0, -0.0, 3.75, 1e-3, 1e10]) for _ in range(length)])
    if chosen < 0.57:
        return str([complex(rng.randint(-3, 3), rng.randint(-3, 3)) for _ in range(length)])
    if chosen < 0.63:
        return f"np.array([{', '.join(rng.choice(['1', '2.5', '10**20', '-3', '0', 'True']) for _ in range(length))}], dtype=object)"
    return v.whole(rng, rng.choice(v.NUMBERS), (length,), 0.4)


def points(rng):
    """Where to evaluate a polynomial."""
    chosen = rng.random()
    if chosen < 0.3:
        return v.number(rng)
    if chosen < 0.45:
        return rng.choice(["[1, 2, 3]", "(0.5, -1)", "[[1], [2]]", "[]", "[1j, 2]"])
    shape = v.shape(rng, rng.choice([0, 1, 1, 1, 2, 3]), 3)
    return v.array(rng, rng.choice(v.NUMBERS + ["O"]), shape)


def small_number(rng, wrong=0.06):
    """An argument that ought to be a small number that is not negative."""
    if rng.random() < wrong:
        return rng.choice(["-1", "1.5", "2.0", "'a'", "None", "[1]", "np.int8(2)", "np.array(1)", "True"])
    return str(rng.choice([0, 1, 1, 1, 2, 2, 3, 4]))


# np.poly1d ---------------------------------------------------------------------


def poly1d(rng):
    """An instance, with its roots now and then, or another variable."""
    options = v.keywords(rng, r=(0.06, "True"), variable=(0.15, rng.choice(["'z'", "'xy'", "'b'", "None", "''"])))
    return f"np.poly1d({coefficients(rng)}{options})"


def poly1d_methods(rng):
    p, q = poly1d(rng), poly1d(rng)
    other = rng.choice([q, q, coefficients(rng), v.number(rng)])
    chosen = rng.random()
    if chosen < 0.25:
        operator = rng.choice(["+", "-", "*", "/", "==", "!=", "//", "%"])
        return rng.choice([f"{p} {operator} {other}", f"{other} {operator} {p}"])
    if chosen < 0.32:
        return f"{p} ** {small_number(rng)}"
    if chosen < 0.45:
        if rng.random() < 0.33:
            # Large coefficients are rounded, in the order in which BLAS adds them.
            return f"{p}({q}){CLOSE}"
        return f"{p}({points(rng)})"
    if chosen < 0.65:
        return f"{rng.choice(['str', 'str', 'repr', 'len', 'list', 'print', '-', '+', 'np.asarray', 'hash', 'bool'])}({p})"
    if chosen < 0.78:
        name = rng.choice(["coeffs", "c", "coef", "coefficients", "order", "o", "variable", "roots", "r"])
        return roots(f"{p}.{name}") if name[0] == "r" else f"{p}.{name}"
    if chosen < 0.85:
        return f"{p}[{rng.choice([0, 1, 2, 5, -1, 'None', '1.0', 'slice(2)'])}]"
    if chosen < 0.91:
        return f"p = {p}\np[{rng.choice([0, 1, 2, 5, -1])}] = {v.number(rng)}\np"
    if chosen < 0.94:
        return rng.choice([f"np.poly1d({p})", f"np.poly1d({p}, variable='t')", f"p = {p}\np.c = [1, 2]", f"p = {p}\np.coeffs *= 2\np",
                           f"np.array({p}, dtype='c8')", f"np.array({p}, copy=None)"])  # fmt: skip
    if rng.random() < 0.5:
        return f"{p}.deriv({small_number(rng)})"
    options = v.keywords(rng, k=(0.5, rng.choice(["1", "[1, 2]", "[0.5]", "None", "[1, 2, 3, 4, 5]"])))
    return f"{p}.integ({small_number(rng)}{options})"


def polynomial_functions(rng):
    """poly, roots, polyval, polyadd, polysub, polymul, polydiv, polyder and polyint."""
    name = rng.choice(["poly", "roots", "polyval", "polyadd", "polysub", "polymul", "polydiv", "polyder", "polyint"])
    p = poly1d(rng) if rng.random() < 0.15 else coefficients(rng)
    q = poly1d(rng) if rng.random() < 0.15 else coefficients(rng)
    if name == "poly":
        if rng.random() < 0.25:
            n = rng.randint(1, 3)
            p = v.whole(rng, rng.choice(["i4", "f8", "c16", "f4"]), (n, n), largest=3)
        return f"np.poly({p}){CLOSE}"
    if name == "roots":
        return roots(f"np.roots({p})")
    if name == "polyval":
        x = rng.choice([q, points(rng), points(rng)])
        return f"np.polyval({p}, {x}){CLOSE if 'poly1d' in x else ''}"
    if name in ("polyder", "polyint"):
        options = v.keywords(rng, m=(0.6, small_number(rng)))
        if name == "polyint":
            options += v.keywords(rng, k=(0.4, rng.choice(["1", "[1, 2]", "[1, 2, 3, 4]", "1j", "None", "[[1]]"])))
        return f"np.{name}({p}{options})"
    return f"np.{name}({p}, {q})"


def data_to_fit(rng):
    """Points, values and an order for a polynomial, which is well determined."""
    count = rng.randint(3, 8)
    x = sorted(rng.sample(range(-6, 7), count))
    if rng.random() < 0.5:
        x = [n / 4 for n in x]
    kind = rng.choice(["f8", "f8", "f8", "i4", "c16", "f4"])
    y = v.whole(rng, kind, rng.choice([(count,), (count,), (count, 2), (count, 1)]))
    degree = rng.randint(0, min(count - 1, 3))
    x = str(x) if rng.random() < 0.6 else f"np.array({x}, dtype={rng.choice(['f8', 'f8', 'c16'])!r})"
    if rng.random() < 0.08:
        x, y, degree = rng.choice([
            (x, y, -1), ("[]", "[]", degree), (x, y, 1.5), (x + "[1:]", y, degree), ("[[1, 2]]", "[1]", 1),
            (x, y, "'a'"), (x, "3", 1), (x, y, f"[{degree}]"), (x, y, "[0, 1]"), (x, y, "[]"), (x, y, "[-1]"),
        ])  # fmt: skip
    return count, x, y, degree


def polyfit(rng):
    count, x, y, degree = data_to_fit(rng)
    weights = f"[{', '.join(rng.choice(['1', '2', '0.5']) for _ in range(count if rng.random() < 0.95 else 2))}]"
    options = v.keywords(
        rng,
        rcond=(0.15, rng.choice(["1e-10", "0.5", "None"])),
        full=(0.25, "True"),
        w=(0.25, weights),
        cov=(0.3, rng.choice(["True", "'unscaled'"])),
    )
    return f"np.polyfit({x}, {y}, {degree}{options}){'  # close: 1e-5' if 'f4' in y else CLOSE}"


# np.polynomial: functions --------------------------------------------------------


def functions_of_coefficients(rng):
    module, prefix, _ = rng.choice(FAMILIES)
    name = f"np.polynomial.{module}.{prefix}"
    a, b = coefficients(rng), coefficients(rng)
    chosen = rng.choice(["binary", "binary", "binary", "unary", "pow", "calculus", "calculus", "roots", "conversion", "line", "gauss"])
    if chosen == "binary":
        return f"{name}{rng.choice(['add', 'sub', 'mul', 'div'])}({a}, {b})"
    if chosen == "unary":
        functions = ["mulx", "companion", "trim"] + (["weight"] if prefix != "poly" else [])
        return f"{name}{rng.choice(functions)}({a})"
    if chosen == "pow":
        options = v.keywords(rng, maxpower=(0.3, small_number(rng)))
        return f"{name}pow({coefficients(rng, 3)}, {small_number(rng)}{options})"
    if chosen == "calculus":
        shape = v.shape(rng, rng.choice([1, 2, 2, 3]), 4)
        if rng.random() < 0.5:
            a = v.whole(rng, rng.choice(v.NUMBERS + ["O"]), shape)
        options = v.keywords(rng, m=(0.6, small_number(rng)), scl=(0.3, rng.choice(SCALARS)))
        options += v.keywords(rng, axis=(0.3, v.axis(rng, len(shape), none=0.02, several=0.02)))
        if rng.random() < 0.5:
            return f"{name}der({a}{options})"
        constants = rng.choice(["1", "[1]", "[1, 2]", "[[1, 2]]", "[]", "[1, 2, 3, 4, 5]", "[0.5, 1]"])
        options += v.keywords(rng, k=(0.3, constants), lbnd=(0.3, rng.choice([*SCALARS, "[1]"])))
        return f"{name}int({a}{options})"
    if chosen == "roots":
        return rng.choice([roots(f"{name}roots({a})"), f"{name}fromroots({a}){CLOSE}"])
    if chosen == "conversion":
        if prefix != "poly":
            name = f"np.polynomial.{module}."
            return name + rng.choice([f"poly2{prefix}", f"{prefix}2poly"]) + f"({a})"
        return f"np.polynomial.polynomial.polyvalfromroots({points(rng)}, {points(rng)}, tensor={rng.choice([True, False])})"
    if chosen == "line":
        numbers = rng.sample([*SCALARS, "[1, 2]", "'a'"], 2)
        return rng.choice([f"{name}line({numbers[0]}, {numbers[1]})", f"{name}{rng.choice(['domain', 'zero', 'one', 'x'])}"])
    if prefix == "cheb" and rng.random() < 0.6:
        return rng.choice([
            f"{name}pts1({small_number(rng)})", f"{name}pts2({small_number(rng)})",
            f"{name}interpolate(lambda x: x ** 2 - 1, {small_number(rng)}){CLOSE}",
            f"{name}interpolate(lambda x, a: a * x, {small_number(rng)}, args=(2,)){CLOSE}",
        ])  # fmt: skip
    if prefix == "poly":
        return f"{name}valfromroots({points(rng)}, {coefficients(rng)})"
    degree = rng.choice([small_number(rng), rng.randint(5, 40)])
    return f"{name}gauss({degree}){CLOSE}"


def evaluation(rng):
    """val, val2d, val3d, valnd, grid2d, grid3d, vander, vander2d and vander3d."""
    module, prefix, _ = rng.choice(FAMILIES)
    count = rng.choice([1, 1, 2, 3])
    kinds = [rng.choice(v.NUMBERS + ["O"]) for _ in range(2)]
    shape = v.shape(rng, rng.choice([0, 1, 1, 2]), 3)
    same = rng.random() < 0.9
    where = [v.array(rng, kinds[0], shape if same else v.shape(rng, 1, 3)) for _ in range(count)]
    name = f"np.polynomial.{module}.{prefix}"
    dimensions = f"{count}d" if count > 1 else ""
    if rng.random() < 0.4:
        degrees = [small_number(rng) for _ in range(count)]
        degrees = degrees[0] if count == 1 else f"[{', '.join(degrees)}]"
        if rng.random() < 0.04:
            degrees = rng.choice(["[1]", "[1, 2, 3, 4]", "2", "None"])
        return f"{name}vander{dimensions}({', '.join(where)}, {degrees})"
    c = v.array(rng, kinds[1], v.shape(rng, count + rng.choice([0, 0, 0, 1, -1]), 3))
    if count == 1:
        options = v.keywords(rng, tensor=(0.3, rng.choice(["False", "True"])))
        return f"{name}val({where[0]}, {c}{options})"
    if rng.random() < 0.25:
        return f"{name}valnd([{', '.join(where)}], {c})"
    return f"{name}{rng.choice(['val', 'grid'])}{dimensions}({', '.join(where)}, {c})"


def fit(rng):
    module, prefix, name = rng.choice(FAMILIES)
    count, x, y, degree = data_to_fit(rng)
    weights = f"[{', '.join(rng.choice(['1', '2', '0.5']) for _ in range(count if rng.random() < 0.95 else 2))}]"
    options = v.keywords(
        rng, rcond=(0.15, rng.choice(["1e-10", "0.5", "None"])), full=(0.25, "True"), w=(0.25, weights)
    )
    if type(degree) is int and degree > 0 and rng.random() < 0.15:
        degree = sorted(rng.sample(range(degree + 1), rng.randint(1, degree)))
    close = "  # close: 1e-5" if "f4" in y else CLOSE
    if rng.random() < 0.5:
        return f"np.polynomial.{module}.{prefix}fit({x}, {y}, {degree}{options}){close}"
    y = y if ", 2)" not in y else y + "[..., 0]"
    options += frame(rng, 0.3, "[]")
    return f"np.polynomial.{name}.fit({x}, {y}, {degree}{options}){close}"


def utilities(rng):
    a, b = coefficients(rng), coefficients(rng)
    interval = rng.choice(["[0, 1]", "[-1, 1]", "(2, 4)", "[1j, 2]", "[0, 0]", "np.array([0, 3])", "[1]"])
    call = rng.choice([
        f"as_series([{a}, {b}])", f"as_series([{a}, {b}], trim=False)", f"as_series({a})",
        f"trimseq({a})", f"trimcoef({a})", f"trimcoef({a}, {rng.choice(['2', '0.5', '-1', '100', 'None'])})",
        f"getdomain({a})", f"mapparms([0, 2], {interval})", f"mapdomain({points(rng)}, [-1, 1], {interval})",
        f"format_float({v.number(rng)})", f"format_float({v.number(rng)}, parens=True)",
    ])  # fmt: skip
    return f"np.polynomial.polyutils.{call}"


# np.polynomial: classes -----------------------------------------------------------


def frame(rng, probability=0.2, *others):
    """The arguments domain, window and symbol."""
    intervals = ["[0, 2]", "[-1, 1]", "[-1.5, 2.5]", "(0, 1)", "None", "np.array([0, 4], dtype='f4')", *others]
    if rng.random() < 0.03:
        intervals = ["[1, 2, 3]", "[1, 1]", "3", "[]", "'ab'", "[1j, 2]"]
    symbols = ["'t'", "'z'", "'lambda_'"] + (["'1'", "''", "3", "'a b'"] if rng.random() < 0.1 else [])
    return v.keywords(
        rng,
        domain=(probability, rng.choice(intervals)),
        window=(probability / 2, rng.choice(intervals)),
        symbol=(probability / 2, rng.choice(symbols)),
    )


def series(rng, name=None):
    """An instance of one of the classes."""
    name = name or rng.choice(FAMILIES)[2]
    return f"np.polynomial.{name}({coefficients(rng, wrong=0.02)}{frame(rng)})"


def operators(rng):
    name = rng.choice(FAMILIES)[2]
    p = series(rng, name)
    q = rng.choice([series(rng, name), series(rng, name), coefficients(rng), rng.choice(SCALARS), series(rng)])
    chosen = rng.random()
    if chosen < 0.15:
        return f"{p} ** {small_number(rng)}{CLOSE}"
    if chosen < 0.25:
        return rng.choice([f"divmod({p}, {q})", f"divmod({q}, {p})"]) + CLOSE
    if chosen < 0.3:
        return rng.choice([f"-{p}", f"+{p}", f"len({p})", f"list({p})", f"hash({p})", f"iter({p}).__next__()"])
    operator = rng.choice(["+", "-", "*", "/", "//", "%", "==", "!="])
    return rng.choice([f"{p} {operator} {q}", f"{q} {operator} {p}"]) + CLOSE


def methods(rng):
    name = rng.choice(FAMILIES)[2]
    p = series(rng, name)
    size = small_number(rng)
    options = v.keywords(rng, m=(0.6, size))
    integ = options + v.keywords(rng, k=(0.3, rng.choice(["1", "[1, 2]", "[]"])), lbnd=(0.3, rng.choice(["1", "0.5", "[1]"])))
    kinds = rng.sample(FAMILIES, 1)[0][2]
    conversion = v.keywords(rng, kind=(0.7, f"np.polynomial.{kinds}")) + frame(rng).replace(", symbol=", ", window=")
    if conversion.count("window=") > 1:
        conversion = ""
    linspace = v.keywords(rng, n=(0.8, small_number(rng)), domain=(0.3, "[0, 1]"))
    call = rng.choice([
        f"({points(rng)})", f"({points(rng)})", f"({series(rng, name)})", ".copy()", ".degree()", f".cutdeg({size})",
        f".trim({rng.choice(['', '0', '2', '100', '-1', 'None'])})", f".truncate({size})", f".truncate({size})",
        f".convert({conversion})", f".convert({conversion})", ".mapparms()", f".integ({integ})", f".integ({integ})",
        f".deriv({options})", ".roots()", f".linspace({linspace})", ".symbol", ".symbol = 'y'", ".basis_name", ".maxpower",
        f".has_samecoef({series(rng, name)})", f".has_samedomain({series(rng)})", f".has_samewindow({series(rng)})",
        f".has_sametype({series(rng)})", ".__getstate__()", ".__reduce_ex__(2)[2]",
    ]).replace("(, ", "(")  # fmt: skip
    return roots(p + call) if call == ".roots()" else p + call + CLOSE


def class_methods(rng):
    name = rng.choice(FAMILIES)[2]
    options = frame(rng)
    if name == "Chebyshev" and rng.random() < 0.3:
        options = v.keywords(rng, domain=(0.5, "[0, 2]"))
        return f"np.polynomial.Chebyshev.interpolate(lambda x: x ** 2 - x, {small_number(rng)}{options}){CLOSE}"
    call = rng.choice([
        f"fromroots({coefficients(rng, 4)}{frame(rng, 0.3, '[]')})", f"identity({options.removeprefix(', ')})",
        f"basis({small_number(rng)}{options})", f"cast({series(rng)}{options.split(', symbol=')[0]})", "domain", "window",
    ])  # fmt: skip
    return f"np.polynomial.{name}.{call}{CLOSE}"


def printing(rng):
    """Instances as text, in every style and with print options."""
    if rng.random() < 0.7:
        p = series(rng)
        numbers = [rng.choice(["1.0", "-2.5", "0.0", "1e10", "1e-7", "np.nan", "-np.inf", "1/3", "123.456", "-0.0", "1e8"]) for _ in range(rng.choice([1, 2, 3, 12]))]
        if rng.random() < 0.6:
            p = f"np.polynomial.{rng.choice(FAMILIES)[2]}([{', '.join(numbers)}]{frame(rng, 0.4)})"
        call = rng.choice([f"str({p})", f"format({p}, 'ascii')", f"format({p}, 'unicode')", f"repr({p})", f"{p}._repr_latex_()", f"format({p}, 'x')"])
    else:
        call = f"str({poly1d(rng)})"
    if rng.random() < 0.15:
        style = rng.choice(["'ascii'", "'unicode'", "'other'"])
        return f"np.polynomial.set_default_printstyle({style})\ntext = {call}\nnp.polynomial.set_default_printstyle('unicode')\ntext"
    options = v.keywords(
        rng,
        precision=(0.4, rng.choice([0, 1, 3, 12])),
        floatmode=(0.3, rng.choice(["'fixed'", "'unique'", "'maxprec'", "'maxprec_equal'"])),
        sign=(0.2, rng.choice(["'+'", "' '", "'-'"])),
        linewidth=(0.3, rng.choice([1, 10, 30, 75])),
        nanstr=(0.1, "'none'"),
        infstr=(0.1, "'oo'"),
        suppress=(0.1, "True"),
    )
    if options and rng.random() < 0.6:
        return f"with np.printoptions({options.removeprefix(', ')}):\n    text = {call}\ntext"
    return call


CASES = [
    (poly1d_methods, 14),
    (polynomial_functions, 14),
    (polyfit, 5),
    (functions_of_coefficients, 18),
    (evaluation, 12),
    (fit, 5),
    (utilities, 5),
    (operators, 10),
    (methods, 12),
    (class_methods, 5),
    (printing, 8),
]


def case(rng):
    functions, weights = zip(*CASES)
    return rng.choices(functions, weights)[0](rng)
