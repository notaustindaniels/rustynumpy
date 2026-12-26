"""Assertions of `np.testing` about values that are nearly equal, and its helpers.

The module is the same Python code in both packages. But the text of an assertion that fails
is made of the results of many other functions: comparisons, reductions, `argwhere`,
`broadcast_to`, `array2string`. So most of the code here has two values `x` and `y` with a
small difference, and takes the text with `attempt`.

`case` chooses between assertions about arrays, scalars and containers, distances in units in
the last place, texts, masked arrays (`numpy.ma.testutils`), expected exceptions and warnings,
and the other helpers.
"""

import values as v

NUMBERS = ["f8"] * 5 + ["f4"] * 2 + ["i8", "i8", "i4", "u1", "u8", "i1", "?", "f2", "c16", "c16", "c8", ">f8"]
OTHERS = ["O", "O", "S3", "U2", "M8[D]", "M8[s]", "m8[s]", "m8[us]", "V4", "T"]
LITTLE = ["1e-3", "1e-6", "1e-7", "1.5e-7", "1e-8", "1e-15", "0.5", "1", "-1", "1e300", "np.nan", "np.inf"]


# Pairs of values -------------------------------------------------------------


def pair(rng):
    """Statements that make `x` and `y`."""
    dtype = v.mostly(rng, NUMBERS, OTHERS + v.STRUCTS, 0.25)
    shape = v.shape(rng)
    x = v.any_array(rng, dtype, shape, layout=0.3)
    if rng.random() < 0.08:
        other = v.mostly(rng, NUMBERS, OTHERS, 0.3)
        return f"x = {x}\ny = {v.any_array(rng, other, v.broadcastable(rng, shape), layout=0.3)}"
    lines = [f"x = {x}", *similar(rng, dtype, shape)]
    if rng.random() < 0.25:
        lines.append(other_form(rng, len(shape)))
    if rng.random() < 0.1:
        lines.append("x, y = y, x")
    return "\n".join(lines)


def similar(rng, dtype, shape):
    """Statements that make a `y` that is like `x`, but maybe not in all elements."""
    kind = dtype.lstrip(">")[0] if isinstance(dtype, str) and "," not in dtype else "V"
    chosen = rng.random()
    if chosen < 0.12 or 0 in shape:
        return ["y = x.copy()"]
    if chosen < 0.45 and kind in "fcO":
        return [f"y = {rng.choice(['x + {}', 'x - {}', 'x * (1 + {})', 'x + x * {}']).format(rng.choice(LITTLE))}"]
    if chosen < 0.55 and kind == "f":
        return [f"y = np.nextafter(x, {rng.choice(['np.inf', '-np.inf', '0', '-x'])})"]
    if chosen < 0.6 and kind in "iufcm":
        return [f"y = {rng.choice(['-x', 'x + 1', 'x - 1', 'x * 2', 'x // 2', 'abs(x)', 'x * 0', '1 / x'])}"]
    # Messages have the places of up to five elements.
    count = rng.choice([1, 1, 1, 2, 3, 7])
    places = ["tuple(i - 1 for i in x.shape)", *(repr(tuple(rng.randrange(n) for n in shape)) for _ in range(count))]
    return ["y = x.copy()", *(f"y[{rng.choice(places)}] = {element(rng, dtype)}" for _ in range(count))]


def element(rng, dtype):
    if dtype == "T":
        return rng.choice(["'ab'", "''", "'another string'"])
    if isinstance(dtype, str) and dtype.lstrip(">")[0] in "fc" and rng.random() < 0.3:
        return rng.choice(["np.nan", "np.inf", "-np.inf", "-0.0", "0.0"])
    return v.element(rng, dtype)


def other_form(rng, ndim):
    """A statement that gives `y` another shape, dtype or class."""
    forms = [
        "y = y.tolist()", "y = y[..., None]", "y = y.ravel()", "y = y[:1]" if ndim else "y = y[None]", "y = y.T",
        "y = y.flat[0] if y.size else 0", "y = y[()]", "y = y.astype('f4')", "y = y.astype('f8')", "y = y.astype('O')",
        "y = y.astype('i8')", "y = y.astype('c16')", "y = y.astype('U5')", "y = y.astype(y.dtype.newbyteorder())",
        "y = y.view(Subclass)", "y = np.ma.array(y)", "y = np.ma.array(y, mask=True)", "y = None", "y = 'text'",
        "x, y = np.ma.array(x), np.ma.array(y, mask=x != y)", "y = np.ma.array(y, mask=x == y)",
        "y = np.ma.masked", "x, y = x.view(Subclass), y.view(Subclass)", "x, y = x.tolist(), y.tolist()",
        "x, y = x[()], y[()]", "x, y = np.broadcast_to(x, (2, *x.shape)), np.broadcast_to(y, (2, *y.shape))",
    ]  # fmt: skip
    if ndim == 2:
        forms += ["y = np.matrix(y)", "x, y = np.matrix(x), np.matrix(y)", "y = y[::-1]", "y = y[:, 0]"]
    return rng.choice(forms)


# Assertions about them -------------------------------------------------------


def message(rng):
    return rng.choice(["'text'", "'two\\nlines'", "'long ' * 15", "3", "None", "['a']", "''"])


def tolerance(rng):
    numbers = ["0", "1e-7", "1e-5", "1e-3", "0.5", "1", "1e-16", "np.inf", "np.float32(1e-3)", "np.nan", "-1"]
    return v.mostly(rng, numbers, ["None", "'a'", "[1e-3]", "np.array([1e-3])", "np.array(1e-3)", "x", "1j",
                                   "np.timedelta64(1, 's')", "np.timedelta64(0, 'D')"], 0.12)  # fmt: skip


def comparison(rng):
    """The name of an assertion, and its keyword arguments."""
    name = rng.choice(
        ["equal", "almost_equal", "array_equal", "array_equal", "array_almost_equal", "array_less"]
        + ["allclose"] * 3 + ["array_compare"]
    )  # fmt: skip
    given = v.chosen(rng, err_msg=(0.15, message(rng)), verbose=(0.1, rng.choice(["False", "True", "0"])))
    if name in ("equal", "array_equal", "array_less", "allclose", "array_compare"):
        given |= v.chosen(rng, strict=(0.15, rng.choice(["True", "True", "False", "1"])))
    if name in ("almost_equal", "array_almost_equal"):
        usual = ["0", "1", "3", "6", "7", "8", "15", "-2"]
        given |= v.chosen(rng, decimal=(0.5, v.mostly(rng, usual, ["2.5", "np.int8(4)", "None", "'a'", "np.array(3)", "400"])))
    if name == "allclose":
        given |= v.chosen(
            rng, rtol=(0.4, tolerance(rng)), atol=(0.4, tolerance(rng)), equal_nan=(0.2, rng.choice(["False", "True"]))
        )
    if name == "array_compare":
        given |= v.chosen(
            rng,
            header=(0.5, "'Header'"),
            precision=(0.3, rng.choice(["0", "2", "15", "None", "-1"])),
            equal_nan=(0.3, rng.choice(["False", "True"])),
            equal_inf=(0.3, rng.choice(["False", "True"])),
            names=(0.2, "('first', 'second')"),
        )
    return f"np.testing.assert_{name}", given


OPERATORS = [
    "np.equal", "np.less", "np.greater_equal", "np.not_equal", "np.isclose", "np.array_equal", "np.logical_and",
    "lambda a, b: a == b", "lambda a, b: a <= b", "lambda a, b: True", "lambda a, b: False", "lambda a, b: a",
    "np.subtract", "np.shares_memory", "lambda a, b: None",
]  # fmt: skip


def assertion(rng):
    """An assertion about `x` and `y`. Most return the text of the error."""
    function, given = comparison(rng)
    first = f"{rng.choice(OPERATORS)}, " if function.endswith("compare") else ""
    arguments = f"{first}x, y{v.shuffled(rng, given)}"
    if rng.random() < 0.15:
        return f"{function}({arguments})"
    return f"attempt({function}, {arguments})"


def arrays(rng):
    return f"{pair(rng)}\n{assertion(rng)}"


def units(rng):
    """Distances in units in the last place."""
    dtype = v.mostly(rng, v.FLOATS, ["i4", "c16", "c8", "O", "?", "u8", ">f8", "M8[D]", "S3"])
    shape = v.shape(rng)
    lines = [f"x = {v.any_array(rng, dtype, shape, layout=0.3)}", *similar(rng, dtype, shape)]
    if rng.random() < 0.15:
        lines.append(other_form(rng, len(shape)))
    number = v.mostly(rng, ["0", "1", "2", "10", "1e6"], ["-1", "np.nan", "None", "'a'", "x", "np.int8(3)", "1.5"])
    other = rng.choice(["'f4'", "'f8'", "'f2'", "np.float32", "np.float64", "'i4'", "'c8'", "None", "''"])
    call = rng.choice([
        "attempt(np.testing.assert_array_almost_equal_nulp, x, y)",
        f"attempt(np.testing.assert_array_almost_equal_nulp, x, y, {number})",
        "attempt(np.testing.assert_array_max_ulp, x, y)",
        f"attempt(np.testing.assert_array_max_ulp, x, y, {number})",
        f"attempt(np.testing.assert_array_max_ulp, x, y, maxulp={number}, dtype={other})",
        "attempt(np.testing._private.utils.nulp_diff, x, y)",
        f"attempt(np.testing._private.utils.nulp_diff, x, y, dtype={other})",
        "attempt(np.testing._private.utils.integer_repr, x)",
    ])  # fmt: skip
    return "\n".join([*lines, call])


# Scalars and containers ------------------------------------------------------


def single(rng):
    """A value for a comparison without arrays."""
    chosen = rng.random()
    if chosen < 0.6:
        return v.number(rng)
    if chosen < 0.8:
        return v.any_scalar(rng)
    return rng.choice([
        "'text'", "b'text'", "None", "[]", "()", "{}", "[1, 2.5]", "(1, np.nan)", "np.nan", "np.array(1.5)",
        "np.array([1, 2])", "np.ma.masked", "object", "np.dtype('i4')", "{1, 2}", "float('nan')", "1j", "-0.0",
    ])  # fmt: skip


def near(rng):
    """A value that is like `x`, or has nothing to do with it."""
    like = ["x", "x + 1e-7", "x * (1 + 1e-7)", "-x", "x + 0j", "np.array(x)", "[x]", "np.float32(x)"]
    return v.mostly(rng, like, [single(rng)], 0.4)


def scalars(rng):
    lines = [f"x = {single(rng)}", f"y = {near(rng)}"]
    if rng.random() < 0.3:
        given = v.keywords(
            rng,
            significant=(0.5, v.mostly(rng, ["1", "3", "7", "12", "-1", "0"], ["2.5", "None", "'a'", "400"])),
            err_msg=(0.2, message(rng)),
            verbose=(0.1, "False"),
        )
        return "\n".join([*lines, f"attempt(np.testing.assert_approx_equal, x, y{given})"])
    return "\n".join([*lines, assertion(rng)])


def container(rng, depth):
    """Lists, tuples and dicts, with arrays and scalars in them."""
    chosen = rng.random()
    if depth == 0 or chosen < 0.2:
        if rng.random() < 0.3:
            return v.any_array(rng, v.mostly(rng, NUMBERS, OTHERS), v.shape(rng, ndim=rng.choice([0, 1, 2]), largest=3), 0.2)
        return single(rng)
    items = [container(rng, depth - 1) for _ in range(rng.choice([0, 1, 2, 2, 3]))]
    if chosen < 0.5:
        return f"[{', '.join(items)}]"
    if chosen < 0.7:
        return f"({''.join(f'{item}, ' for item in items)})"
    keys = rng.sample(["'a'", "'b'", "1", "(1, 2)", "None", "np.int8(5)"], len(items))
    return "{" + ", ".join(f"{key}: {item}" for key, item in zip(keys, items)) + "}"


def containers(rng):
    """Containers that are the same, or differ in one place that the message names."""
    lines = [f"x = {container(rng, 2)}", "y = copy.deepcopy(x)"]
    change = rng.choice([
        "y = [*y, 1] if isinstance(y, list) else y",
        f"if isinstance(y, list) and y: y[-1] = {container(rng, 1)}",
        f"if isinstance(y, dict): y[{rng.choice(['1', 'None', chr(39) + 'a' + chr(39)])}] = {container(rng, 1)}",
        "if isinstance(y, dict) and y: y.popitem()",
        f"y = {container(rng, 2)}",
        "y = type(y)(y) if isinstance(y, (list, tuple)) else y",
    ])  # fmt: skip
    given = v.keywords(rng, err_msg=(0.2, message(rng)), verbose=(0.1, "False"), strict=(0.1, "True"))
    function = rng.choice(["assert_equal"] * 4 + ["assert_almost_equal", "assert_array_equal"])
    if function == "assert_almost_equal":
        given = ""
    return "\n".join(["import copy", *lines, change, f"attempt(np.testing.{function}, x, y{given})"])


# Texts -----------------------------------------------------------------------

LINES = ["'one\\ntwo\\nthree\\n'", "'one\\ntwo\\nthree'", "'one\\n2\\nthree\\n'", "'one\\ntwo\\nthr3e\\n'", "'two\\nthree\\n'",
         "'one\\ntwo\\nthree\\nfour\\n'", "''", "'one'", "'one\\n\\ntwo'", "'\\n'", "b'one'", "np.str_('one\\ntwo')", "None",
         "np.array('one')", "str(np.arange(3))", "repr(np.arange(3.0))"]  # fmt: skip


def texts(rng):
    """Comparisons of strings, and the functions that make messages."""
    value = v.any_array(rng, v.mostly(rng, NUMBERS, OTHERS + v.STRUCTS, 0.3), v.shape(rng), 0.2)
    if rng.random() < 0.4:
        return f"attempt(np.testing.assert_string_equal, {rng.choice(LINES)}, {rng.choice(LINES)})"
    if rng.random() < 0.3:
        return f"x = {value}\nattempt(np.testing.print_assert_equal, 'Test', {rng.choice(['x.tolist()', 'x', '1'])}, {single(rng)})"
    given = v.keywords(
        rng,
        header=(0.2, "'Header'"),
        verbose=(0.1, "False"),
        names=(0.2, rng.choice(["('first', 'second')", "['x']", "'xy'"])),
        precision=(0.4, rng.choice(["0", "3", "15", "None", "'a'", "-1"])),
    )
    return f"x = {value}\nattempt(np.testing.build_err_msg, [x, {single(rng)}], {message(rng)}{given})"


# Exceptions and warnings -----------------------------------------------------

FAILING = {
    "np.zeros(-1)": ("ValueError", "negative dimensions"),
    "np.arange(3).reshape(2, 2)": ("ValueError", "cannot reshape"),
    "np.arange(3)[5]": ("IndexError", "out of bounds"),
    "np.dtype('wrong')": ("TypeError", "data type .* not understood"),
    "np.arange(3) + np.arange(4)": ("ValueError", "could not be broadcast"),
    "np.linalg.inv(np.zeros((2, 2)))": ("np.linalg.LinAlgError", "Singular"),
    "np.arange(3).sum(axis=1)": ("np.exceptions.AxisError", "axis 1 is out of bounds"),
    "np.array(['a']) + 1": ("np._core._exceptions.UFuncTypeError", "did not contain a loop"),
    "np.arange(3)": (None, "nothing"),
}
WARNING = {
    "np.log(-1.0)": "RuntimeWarning",
    "np.divide([1.0, 0.0], 0)": "RuntimeWarning",
    "np.int8(100) + np.int8(100)": "RuntimeWarning",
    "np.float32(1e38) * np.float32(10)": "RuntimeWarning",
    "np.mean([])": "RuntimeWarning",
    "np.nanmax([np.nan, np.nan])": "RuntimeWarning",
    "np.array([1j]).astype(float)": "np.exceptions.ComplexWarning",
    "np.polyfit([1.0, 2.0], [1.0, 2.0], 5)[0] > 5": "np.exceptions.RankWarning",
    "setattr(np.arange(6), 'shape', (3, 2))": "DeprecationWarning",
    "np.testing.assert_warns(RuntimeWarning, np.log, -1.0)": "DeprecationWarning",
    "np.arange(3)": "UserWarning",
}
CATEGORIES = ["RuntimeWarning", "DeprecationWarning", "Warning", "UserWarning", "np.exceptions.ComplexWarning"]
PATTERNS = ["''", "'divide'", "'invalid value'", "'DIVIDE'", "'.*overflow'", "'Mean'", "'nothing'", "'('"]


def exceptions(rng):
    """`assert_raises`, with a function and as a context, and `assert_`."""
    code, (error, text) = rng.choice(list(FAILING.items()))
    if error is None or rng.random() < 0.25:
        error = rng.choice(["ValueError", "TypeError", "Exception", "(ValueError, IndexError)", "AssertionError", "int"])
    if rng.random() < 0.1:
        return f"attempt(np.testing.assert_, {single(rng)}, {rng.choice(['3', chr(39) + 'text' + chr(39), 'lambda: 5', 'len', 'None'])})"
    pattern = rng.choice([text, text, "nothing", "^np", "("])
    if rng.random() < 0.4:
        if rng.random() < 0.5:
            return f"attempt(np.testing.assert_raises, {error}, lambda: {code})"
        return f"attempt(np.testing.assert_raises_regex, {error}, {pattern!r}, lambda: {code})"
    regex = f"_regex({error}, {pattern!r})"
    extra = rng.choice(["", "", ", msg='text'", ", wrong=1"])
    context = rng.choice([regex, f"({error}{extra})"])
    return (
        f"def check():\n    with np.testing.assert_raises{context} as caught:\n        {code}\n"
        f"    return type(caught.exception).__name__, str(caught.exception)\nattempt(check)"
    )


def caught_warnings(rng):
    """The helpers that record, suppress or expect warnings."""
    codes = [rng.choice(list(WARNING)) for _ in range(rng.randint(1, 3))]
    body = "".join(f"\n        {code}" for code in codes)
    shown = "[(w.category.__name__, str(w.message)) for w in log]"
    category = rng.choice([*WARNING.values(), "Warning"])
    chosen = rng.random()
    if chosen < 0.2:
        function = rng.choice([f"assert_warns, {category}", "assert_no_warnings"])
        calls = ["np.log, -1.0", "np.arange, 3", "np.mean, []", "np.zeros, -1", "", "np.divide, 1.0, 0, dtype='f4'", "match='a'"]
        return f"attempt(np.testing.{function}, {rng.choice(calls)})".replace(", )", ")")
    if chosen < 0.35:
        context = rng.choice([f"assert_warns({category})", "assert_no_warnings()"])
        return f"def check():\n    with np.testing.{context}:{body}\nattempt(check)"
    if chosen < 0.5:
        modules = rng.choice(["", ", modules=[np]", ", modules=(np.linalg, np.lib)", ", modules=np", ", modules=[1]"])
        record = rng.choice(["record=True", "record=True", "record=False", "True"])
        after = f"return {shown}" if "True" in record else "return log"
        return (
            f"def check():\n    with np.testing.clear_and_catch_warnings({record}{modules}) as log:"
            f"\n        import warnings\n        warnings.simplefilter({rng.choice(['always', 'ignore', 'error'])!r}){body}\n    {after}\nattempt(check)"
        )
    # The filters are set before the block, inside of it, or in both places.
    rule = rng.choice(["", "", "'always'", "'once'", "'module'", "'location'", "'wrong'", "forwarding_rule='once'"])
    filters = []
    for _ in range(rng.randint(0, 3)):
        given = [rng.choice(CATEGORIES)]
        if rng.random() < 0.6:
            given.append(rng.choice(PATTERNS))
        if rng.random() < 0.15:
            given.append(rng.choice(["module=np", "module=np.linalg"]))
        filters.append(f"log += [sup.record({', '.join(given)})]" if rng.random() < 0.5 else f"sup.filter({', '.join(given)})")
    split = rng.randint(0, len(filters))
    before = "".join(f"\n    {line}" for line in filters[:split])
    inside = "".join(f"\n        {line}" for line in filters[split:])
    return (
        f"def check():\n    log = []\n    sup = np.testing.suppress_warnings({rule}){before}\n"
        f"    with sup:{inside}{body}{body if rng.random() < 0.3 else ''}\n"
        "    return [[(w.category.__name__, str(w.message)) for w in part] for part in [*log, sup.log]]\nattempt(check)"
    )


# Masked arrays ---------------------------------------------------------------


def masked(rng):
    """The assertions of `numpy.ma.testutils`, which is not imported together with `numpy.ma`."""
    lines = ["import importlib", "utils = importlib.import_module(np.__name__ + '.ma.testutils')"]
    if rng.random() < 0.15:
        name = rng.choice(["assert_equal", "fail_if_equal", "assert_not_equal"])
        return "\n".join([*lines, f"x = {container(rng, 2)}", f"attempt(utils.{name}, x, {rng.choice(['x', container(rng, 2)])})"])
    lines.append(pair(rng))
    masks = ["x == y", "x != y", "x > y", "x != x", "True", "False", "np.ma.nomask", "[1, 0]"]
    for name in "xy":
        if rng.random() < 0.7:
            # A mask of another shape is an error.
            lines.append(f"m = attempt(np.ma.array, {name}, mask={rng.choice(masks)})")
            lines.append(f"{name} = m if isinstance(m, np.ndarray) else {name}")
    if rng.random() < 0.1:
        lines.append(rng.choice(["x = np.ma.masked", "y = np.ma.masked", "x, y = x[()], y[()]"]))
    fill = v.mostly(rng, ["True", "False"], ["2.5", "None"], 0.2)
    decimal = v.mostly(rng, ["0", "2", "6", "12"], ["-1", "2.5", "None"], 0.2)
    if rng.random() < 0.2:
        limits = v.keywords(rng, fill_value=(0.4, fill), rtol=(0.4, tolerance(rng)), atol=(0.4, tolerance(rng)))
        if rng.random() < 0.4:
            limits = v.keywords(rng, decimal=(0.6, decimal), fill_value=(0.4, fill))
            return "\n".join([*lines, f"utils.almost(x, y{limits})"])
        return "\n".join([*lines, f"utils.approx(x, y{limits})"])
    text = v.keywords(rng, err_msg=(0.2, message(rng)))
    verbose = v.keywords(rng, verbose=(0.2, "False"))
    name = rng.choice(["array_almost_equal", "array_approx_equal", "almost_equal", "close"])
    call = rng.choice([
        f"utils.assert_equal, x, y{text}",
        f"utils.assert_array_equal, x, y{text}{verbose}",
        f"utils.assert_array_less, x, y{text}{verbose}",
        f"utils.assert_{name}, x, y{v.keywords(rng, decimal=(0.6, decimal))}{text}{verbose}",
        f"utils.assert_array_compare, {rng.choice(OPERATORS)}, x, y{v.keywords(rng, fill_value=(0.4, fill), header=(0.3, repr('Header')))}{text}{verbose}",
        f"utils.fail_if_equal, x, y{text}",
        f"utils.fail_if_array_equal, x, y{text}{verbose}",
        f"utils.assert_mask_equal, np.ma.getmask(x), np.ma.getmask(y){text}",
        "utils.assert_equal_records, x, y",
    ])  # fmt: skip
    return "\n".join([*lines, f"attempt({call})"])


# Other helpers ---------------------------------------------------------------


def helpers(rng):
    """What remains. Times, memory and names of temporary files are not compared."""
    dtype = rng.choice(["'f4'", "np.float64", "'i2'", "'c8'", "'O'", "'S2'"])
    types = "".join(rng.sample("?bhilqpBHILQPefdFDSUVOMm", rng.randint(1, 6)))
    tables = "__import__(np.__name__ + '.testing.print_coercion_tables', fromlist=['a'])"
    overrides = "np.testing.overrides"
    text = "class Tests:\n    def test_a(self): return 1\n    def testB(self): return 2\n    def other(self): return 3\n"
    pattern = rng.choice(["", ", None", ", 'other'", ", '^t'", ", '('"])
    function = rng.choice(["np.add", "np.sin", "np.concatenate", "np.ndarray", "len", "np.array", "np.matmul", "np.frompyfunc(len, 1, 1)"])
    return rng.choice([
        f"list(np.testing._private.utils._gen_alignment_data({dtype}, {rng.choice(['unary', 'binary', 'other'])!r}, {rng.randint(0, 6)}))",
        f"{tables}.print_cancast_table({types!r})",
        f"{tables}.print_coercion_table({types!r}, {rng.randint(0, 3)}, {rng.randint(-2, 3)}, {rng.choice(['True', 'False'])}, use_promote_types={rng.choice(['True', 'False'])})",
        f"{tables}.print_new_cast_table({v.keywords(rng, can_cast=(0.5, 'False'), legacy=(0.5, 'True'), flags=(0.5, 'True'))[2:]})",
        f"{text}np.testing.decorate_methods(Tests, lambda f: lambda self: [f(self)]{pattern})\n[Tests().test_a(), Tests().testB(), Tests().other()]",
        "names = {}\nnp.testing.runstring('a = [1, 2]', names)\nnames = names['a']",
        "type(np.testing.measure('np.arange(3)', times=2)), type(np.testing.jiffies()), type(np.testing.memusage())",
        "np.testing.measure('np.arange(3', label='own')",
        "import os\nwith np.testing.temppath(suffix='.npy') as name:\n    np.save(name, np.arange(3))\n    a = np.load(name)\nname = os.path.exists(name)",
        "import os\nwith np.testing.tempdir() as name:\n    np.savetxt(os.path.join(name, 'a'), np.arange(3))\n    a = os.listdir(name)\nname = os.path.exists(name)",
        f"name = path(b'def f():\\n    \"\"\"\\n    >>> 1 + 1\\n    {rng.randint(2, 3)}\\n    \"\"\"\\n', '.py')\nattempt(np.testing.rundocs, name{rng.choice(['', ', False'])})",
        f"found = []\nnp.testing.run_threaded(found.append, max_workers={rng.randint(1, 4)}, pass_count=True, outer_iterations={rng.randint(0, 2)})\nfound.sort()",
        f"{overrides}.allows_array_ufunc_override({function}), {overrides}.allows_array_function_override({function})",
        f"sorted(f.__name__ for f in {overrides}.get_overridable_numpy_ufuncs())",
        f"sorted(f.__module__ + f.__name__ for f in {overrides}.get_overridable_numpy_array_functions())",
        "[getattr(np.testing, name) for name in ['IS_WASM', 'IS_PYPY', 'IS_PYSTON', 'HAS_REFCOUNT', 'IS_MUSL', 'NOGIL_BUILD', 'IS_64BIT', 'BLAS_SUPPORTS_FPE', 'verbose']]",
        "[name for name in dir(np.testing) if name[:2] != '__']",
        "raise np.testing.IgnoreException('text')",
        "raise np.testing.KnownFailureException",
        "np.testing.break_cycles()",
    ])  # fmt: skip


def cycles(rng):
    """`assert_no_gc_cycles`. It is slow, because it collects all garbage of the process."""
    if rng.random() < 0.5:
        return f"np.testing.assert_no_gc_cycles({rng.choice(['np.zeros, 3', 'np.zeros, -1', 'np.array, [[1, 2], [3]]', 'np.linalg.inv, [[2.0]]'])})"
    # The message has addresses as decimal numbers.
    return (
        "def check():\n    with np.testing.assert_no_gc_cycles():\n        a = np.array([None, 1], dtype='O')\n        a[0] = a\n        del a\n"
        "attempt(check).split(' with id=')[0]"
    )


def case(rng):
    kinds = [arrays, units, scalars, containers, texts, masked, exceptions, caught_warnings, helpers, cycles]
    return rng.choices(kinds, [50, 14, 14, 10, 6, 14, 6, 10, 5, 0.2])[0](rng)
