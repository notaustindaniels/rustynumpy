"""StringDType with every kind of missing value, in everything that arrays can do."""

import values as v

# Objects that stand for a missing string, and what NumPy takes them for: NaN-like is what is
# different from itself, or does not say whether it is.
NAN_LIKE = ["np.nan", "np.nan", "float('nan')", "NA()", "np.datetime64('NaT')", "np.float32('nan')", "decimal.Decimal('NaN')"]
STRINGS = ["''", "'nan'", "'a'", "'__nan__'", "'\u65e5\u672c, too long for the element'", "np.str_('b')"]
OTHERS = ["None", "None", "None", "0", "1.5", "b'a'", "()", "np.int8(3)"]
WRONG = ["NoAnswer()", "np.array([1, 2])", "np.array(['a', 'b'])"]

CLASSES = {
    "NA": """class NA:
    __ne__ = lambda self, other: self
    __bool__ = lambda self: int('is this true?')
    __repr__ = lambda self: 'NA'
""",
    "NoAnswer": """class NoAnswer:
    __ne__ = lambda self, other: 1 / 0
    __repr__ = lambda self: 'NoAnswer'
""",
}

DTYPES = [*v.NUMBERS, *v.TIMES, "S", "U", "O", "S3", "U3", "U40", "S40", "V", "V5", "T", ">U4", ">i4", "i4,f8", "(2,)i4", "M8"]
NUMERIC_TEXTS = ["1", "0", "-3", "1.5", "nan", "inf", "1e5", " 7 ", "1_0", "300", "2147483648", "1+2j", "(1+2j)", "", "x", "0x10", "True",
                 "2020-01-02", "NaT", "1970-01", "99999999999999999999", "\u0663", "1.0", "+5", "1e400", "-0.0", "1\0"]  # fmt: skip


class Source:
    """Collects the statements of a case: the missing value, dtypes and arrays."""

    def __init__(self, rng):
        self.rng = rng
        self.lines = []
        self.na = None
        chosen = rng.random()
        if chosen < 0.85:
            kinds = v.mostly(rng, [NAN_LIKE, STRINGS, OTHERS], [WRONG], 0.01)
            self.na = "na"
            self.lines.append(f"na = {rng.choice(kinds)}")
        self.coerce = rng.random() < 0.85
        arguments = ["na_object=na"] * bool(self.na) + ["coerce=False"] * (not self.coerce)
        self.dtype = f"np.dtypes.StringDType({', '.join(arguments)})"
        # Elements that are often equal to each other or one the beginning of another.
        self.words = [v.text(rng) for _ in range(rng.choice([1, 2, 3, 4]))]
        self.words += [rng.choice(["", "a", "nan", self.words[0] + "x", "x" * rng.choice([15, 16, 255, 256]), "None"])]

    def element(self, missing=0.3):
        if self.na and self.rng.random() < missing:
            return "na"
        return repr(self.rng.choice(self.words))

    def data(self, shape, missing=0.3):
        return v.nested(self.rng, shape, lambda: self.element(missing))

    def array(self, shape, missing=0.3, layout=0.3, writeable=False):
        if 0 in shape:
            text = f"np.zeros({shape}, {self.dtype})"
        else:
            text = f"np.array({self.data(shape, missing)}, {self.dtype})"
        return v.laid_out(self.rng, text, shape, layout, bytewise=False, writeable=writeable)

    def other(self, shape):
        """An operand that goes together with an array of the dtype, more or less."""
        rng = self.rng
        chosen = rng.random()
        if chosen < 0.5:
            return self.array(v.broadcastable(rng, shape))
        if chosen < 0.65:
            return repr(rng.choice(self.words))
        if chosen < 0.7 and self.na:
            return "na"
        words = v.nested(rng, shape, lambda: repr(rng.choice(self.words)))
        if 0 in shape:
            return f"np.zeros({shape}, {rng.choice(['U3', 'T', 'O'])!r})"
        if chosen < 0.8:
            return f"np.array({words}, 'T')"
        if chosen < 0.9:
            return f"np.array({words}, {rng.choice(['U', 'U', 'U3', '>U5'])!r})"
        if chosen < 0.95:
            return f"np.array({self.data(shape)}, object)"
        missing = rng.choice(NAN_LIKE + STRINGS + OTHERS)
        return f"np.array({words}, np.dtypes.StringDType(na_object={missing}))"

    def finish(self, text):
        """The whole code, with the classes and modules that it needs."""
        text = "\n".join([*self.lines, text])
        before = "".join(code for name, code in CLASSES.items() if f"{name}()" in text)
        modules = [name for name in ("decimal", "pickle", "copy", "io") if f"{name}." in text]
        return "".join(f"import {name}\n" for name in modules) + before + text


# Cases -----------------------------------------------------------------------


def comparisons(rng, s):
    shape = v.shape(rng, largest=3)
    a, b = s.array(shape), s.other(shape)
    if rng.random() < 0.3:
        a, b = b, a
    if rng.random() < 0.6:
        return f"{a} {rng.choice(['==', '!=', '<', '<=', '>', '>='])} {b}"
    name = rng.choice(["equal", "not_equal", "less", "less_equal", "greater", "greater_equal", "maximum", "minimum", "add", "fmax"])
    if rng.random() < 0.2:
        return f"np.{rng.choice(['array_equal', 'array_equiv', 'isin', 'strings.equal', 'strings.not_equal'])}({a}, {b})"
    options, before = v.ufunc_options(
        rng,
        shape,
        dtypes=["'?'", "'O'", "'T'", "'U'"],
        outputs=[f"np.zeros({shape}, {rng.choice(['?', 'T', 'O', 'i4', 'U3', s.dtype])!r})", s.array(shape)],
        out=0.15,
        signatures=["'TT->T'", "'TT->?'", "(None, None, 'T')", "'OO->O'"],
    )
    return f"{before}np.{name}({a}, {b}{options})"


def ordering(rng, s):
    shape = v.shape(rng, rng.choice([0, 1, 1, 1, 2]), 5)
    # Values that are neither like NaN nor strings cannot be sorted, so leave them out now and then.
    a = s.array(shape, rng.choice([0.3, 0.3, 0]))
    axis = f", axis={v.axis(rng, len(shape), several=0)}"
    if rng.random() < 0.2:
        # The elements of a small array often and mixed: other algorithms sort long arrays.
        a = f"{s.array((5,), rng.choice([0.2, 0]))}[np.arange({rng.choice([17, 60, 300])}) * {rng.choice([7, 37, 101])} % 97 % 5]"
        axis = ""
    kind = v.sorting(rng)
    b = s.other(shape)
    return rng.choice(
        [
            f"np.sort({a}{axis}{kind})",
            f"np.argsort({a}{axis}{kind})",
            f"a = {a}\na.sort({(axis + kind)[2:]})",
            f"np.unique({a}{rng.choice(['', ', return_index=True, return_inverse=True, return_counts=True', ', equal_nan=False', ', sorted=False'])})",
            f"np.searchsorted(np.sort({a}, axis=None), {b}, side={rng.choice(['left', 'right'])!r})",
            # NumPy crashes when it has to copy the keys, so they are contiguous.
            f"np.lexsort(({s.array(shape, layout=0)}, {s.array(shape, layout=0)}))",
            f"np.{rng.choice(['argmax', 'argmin', 'max', 'min', 'ptp'])}({a}{axis}{rng.choice(['', ', keepdims=True'])})",
            f"np.{rng.choice(['partition', 'argpartition'])}({a}, {rng.choice([0, 1, -1])})",
            f"np.{rng.choice(['union1d', 'intersect1d', 'setdiff1d', 'isin', 'setxor1d'])}({a}, {b})",
            f"np.{rng.choice(['unique_all', 'unique_counts', 'unique_values', 'unique_inverse'])}({a})",
            f"sorted({a}.ravel().tolist(), key=repr)",
        ]
    )


def casts(rng, s):
    shape = v.shape(rng, rng.choice([0, 1, 1, 2]), 4)
    casting = v.mostly(rng, [""], [f", casting={rng.choice(['no', 'equiv', 'safe', 'same_kind', 'unsafe'])!r}"], 0.2)
    casting += v.keywords(rng, copy=(0.05, "False"), order=(0.05, rng.choice(["'F'", "'A'"])), subok=(0.02, "False"))
    if rng.random() < 0.5:
        s.words = [v.mostly(rng, NUMERIC_TEXTS[:9], NUMERIC_TEXTS, 0.2) for _ in range(3)]
    target = rng.choice(DTYPES)
    chosen = rng.random()
    if chosen < 0.4:
        return f"{s.array(shape, rng.choice([0, 0.3]))}.astype({target!r}{casting})"
    if chosen < 0.65:
        code = rng.choice([*v.NUMBERS, *v.TIMES, "S3", "U3", "U20", ">U4", "V4", "i4,f8"])
        return f"{v.array(rng, code, shape)}.astype({s.dtype}{casting})"
    if chosen < 0.75:
        # Objects of all types, also those that are not strings.
        objects = v.nested(rng, shape, lambda: rng.choice([s.element(), s.element(), "1", "None", "np.nan", "b'x'", "2.5", "np.str_('s')", "[1]", "True"]))
        objects = f"np.zeros({shape}, object)" if 0 in shape else f"np.array({objects}, object)"
        return f"{objects}.astype({s.dtype}{casting})"
    if chosen < 0.85:
        items = [rng.choice([s.element(), s.element(), v.number(rng), "None", "b'x'", "np.array('q')", "['a']", "np.nan"]) for _ in range(rng.randint(1, 3))]
        return f"np.array([{', '.join(items)}], {s.dtype})"
    if chosen < 0.93:
        other = rng.choice([f"np.dtypes.StringDType(na_object={rng.choice(NAN_LIKE + STRINGS + OTHERS)})", "np.dtypes.StringDType(coerce=False)", "'T'"])
        return f"{s.array(shape)}.astype({other}{casting})"
    return f"{s.array(shape)}.view({rng.choice([repr(target), 'np.uint8', s.dtype, repr('V16'), repr('T'), repr('S16')])})"


def dtypes(rng, s):
    other = rng.choice(
        [
            s.dtype, "np.dtypes.StringDType()", "np.dtypes.StringDType(coerce=False)", "np.dtypes.StringDType",
            f"np.dtypes.StringDType(na_object={rng.choice(NAN_LIKE + STRINGS + OTHERS)})",
            *(repr(rng.choice(DTYPES)) for _ in range(4)),
        ]
    )  # fmt: skip
    casting = repr(rng.choice(["no", "equiv", "safe", "same_kind", "unsafe"]))
    wrong = ["'a'", "coerce=None", "coerce=1", "coerce='x'", "na_object=None, coerce=True", "5", "x=1", "None", "na=1", "na_object=1, coerce=0"]
    return rng.choice(
        [
            f"d = {s.dtype}\nd, repr(d), str(d), d.name, d.str, d.char, d.kind, d.num, d.itemsize, d.alignment, d.coerce, getattr(d, 'na_object', 'nothing')",
            f"d = {s.dtype}\nhash(d) == hash({other}), d == {other}, d != {other}",
            f"np.promote_types({s.dtype}, {other})",
            f"np.promote_types({other}, {s.dtype})",
            f"np.result_type({s.dtype}, {rng.choice([other, repr('a'), '1', '1.5', 'None', 'np.array(1)'])})",
            f"np.can_cast({s.dtype}, {other}, {casting})",
            f"np.can_cast({other}, {s.dtype}, {casting})",
            f"np.dtypes.StringDType({rng.choice(wrong)})",
            f"d = {s.dtype}\n{rng.choice(['pickle.loads(pickle.dumps(d))', 'copy.copy(d)', 'copy.deepcopy(d)', 'd.__reduce__()'])}",
            f"d = {s.dtype}\n{rng.choice(['d.newbyteorder()', 'd.na_object = 1', 'd.coerce = False', 'del d.na_object', 'd.names', 'd.fields', 'd.metadata', 'd.type(5)', 'd.hasobject', 'd < d', 'len(d)', 'd[0]', 'd * 2', 'd.base'])}",
            f"np.dtype([('a', {s.dtype})])",
            f"np.dtype(({s.dtype}, (2,)))",
            f"np.issubdtype({s.dtype}, {rng.choice(['np.str_', 'np.character', 'np.dtypes.StringDType', 'str', 'np.generic', 'np.object_'])})",
            f"np.{rng.choice(['zeros', 'ones', 'empty'])}({v.shape(rng, 1, 3)}, {s.dtype})",
            f"np.{rng.choice(['isdtype', 'common_type', 'min_scalar_type', 'typename', 'mintypecode', 'finfo'])}({s.dtype}{rng.choice(['', ', ' + repr('numeric')])})",
            f"np.arange(3, dtype={s.dtype})",
            f"np.array({s.array((2,))}, dtype={other})",
        ]
    )


def manipulation(rng, s):
    shape = v.shape(rng, rng.choice([1, 1, 2]), 4)
    a, b = s.array(shape), s.other(shape)
    n = shape[0]
    index = v.mostly(rng, [0, -1, n // 2], [n, -n - 1])
    mask = v.array(rng, "?", shape, 0)
    return rng.choice(
        [
            f"np.concatenate([{a}, {b}]{rng.choice(['', ', axis=None', ', dtype=' + s.dtype, ', dtype=object'])})",
            f"np.{rng.choice(['stack', 'hstack', 'vstack', 'dstack', 'column_stack'])}([{a}, {b}])",
            f"np.where({mask}, {a}, {b})",
            f"np.append({a}, {b})",
            f"np.insert({a}, {index}, {b})",
            f"np.delete({a}, {index})",
            f"np.take({a}, [{index}, 0]{rng.choice(['', ', mode=' + repr('wrap'), ', mode=' + repr('clip')])})",
            f"a = {s.array(shape, layout=0)}\nnp.put(a, [{index}, 0], {b})",
            f"a = {s.array(shape, layout=0)}\nnp.putmask(a, {mask}, {b})",
            f"a = {s.array(shape, layout=0)}\nnp.place(a, {mask}, {b})",
            f"a = {s.array(shape, layout=0)}\nnp.copyto(a, {b}{rng.choice(['', ', where=' + mask, ', casting=' + repr('unsafe')])})",
            f"np.{rng.choice(['repeat', 'tile', 'roll', 'resize'])}({a}, 2)",
            f"np.choose([0, 1, 0], [{s.array((3,))}, {s.array((3,))}])",
            f"np.select([{mask}], [{a}], {s.element()})",
            f"np.pad({a}, 1{rng.choice(['', ', constant_values=' + s.element(), ', mode=' + repr('edge')])})",
            f"np.{rng.choice(['ravel', 'transpose', 'flip', 'atleast_2d', 'squeeze', 'copy', 'ascontiguousarray', 'asfortranarray'])}({a})",
            f"np.compress([True], {a})",
            f"np.{rng.choice(['full_like', 'zeros_like', 'ones_like'])}({a}{', ' + s.element() if rng.random() < 0.5 else ''})",
            f"np.empty_like({a})",
            f"np.full({shape}, {s.element()}, {s.dtype})",
            f"{a}.reshape(-1)",
            f"np.split({a}, 2)",
            f"np.broadcast_to({a}, (2, *{shape}))",
            f"np.triu({a})",
            f"np.diag({a})",
            f"np.block([[{a}, {b}]])",
            f"np.apply_along_axis(lambda x: x[0], 0, {a})",
            f"np.vectorize(lambda x: x, otypes={rng.choice(['None', repr('O'), repr('T'), '[' + s.dtype + ']'])})({a})",
        ]
    )


def elements(rng, s):
    """Reading and writing of single elements and parts."""
    shape = v.shape(rng, rng.choice([1, 1, 2]), 4)
    a = s.array(shape, layout=0.1)
    n = shape[0]
    index = v.mostly(rng, ["0", "-1", "...", ":", "::-1", "1:", f"[{n - 1}, 0]", "[]", "(0,)", "None"], [str(n), "[0, 9]", "'a'", "1.5"])
    if index in ("...",) and rng.random() < 0.3:
        index = v.array(rng, "?", shape, 0)
    value = v.mostly(
        rng,
        [s.element(0.5), s.element(0.5), s.other(shape), "'some longer text that needs memory'"],
        ["1", "2.5", "None", "np.nan", "b'x'", "['a', 'b']", "np.array('x')", "np.str_('s')", "[None]", "object()", "np.float32(0.1)", "10**30", "True", "a"],
        0.3,
    )
    chosen = rng.random()
    if chosen < 0.5:
        return f"a = {a}\na[{index}] = {value}"
    if chosen < 0.6:
        return f"a = {a}\na.fill({value})"
    if chosen < 0.65:
        return f"a = {a}\na.itemset(0, {value})" if rng.random() < 0.1 else f"a = {a}\na.flat[{rng.choice(['0', ':', '[0]'])}] = {value}"
    if chosen < 0.8:
        return f"a = {a}\n[x is {s.na or 'None'} for x in a.ravel().tolist()], a[{index}]"
    if chosen < 0.9:
        return f"a = {a}\nb = a[{index}]\na[...] = 'changed'\nb"
    return f"a = {a}\n{rng.choice(['a.item(0)', 'list(a.flat)', 'type(a[0])', 'a.resize(5)', 'np.nditer(a)', 'len(a)', repr('a') + ' in a', 'a.data', 'a.nbytes', 'a.byteswap()', 'a.setfield(1, ' + repr('u1') + ')', 'hash(a[0]) == hash(a.tolist()[0])'])}"


def reductions(rng, s):
    shape = v.shape(rng, rng.choice([0, 1, 1, 2, 3]), 3)
    a = s.array(shape, rng.choice([0.3, 0.1, 0]))
    options = v.keywords(rng, axis=(0.5, v.axis(rng, len(shape))), keepdims=(0.2, "True"), initial=(0.2, s.element()))
    name = rng.choice(["add", "maximum", "minimum", "equal", "logical_and", "logical_or", "multiply"])
    return rng.choice(
        [
            f"np.{name}.reduce({a}{options})",
            f"np.{name}.accumulate({a})",
            f"np.{rng.choice(['add', 'equal', 'less', 'maximum'])}.outer({a}, {s.other(shape)})",
            f"np.{rng.choice(['sum', 'any', 'all', 'max', 'min', 'prod', 'cumsum', 'mean'])}({a}{options if rng.random() < 0.7 else ''})",
            f"np.{rng.choice(['nonzero', 'count_nonzero', 'argwhere', 'flatnonzero'])}({a})",
            f"np.{rng.choice(['isnan', 'isnan', 'logical_not', 'isfinite', 'isinf', 'negative', 'isnat', 'absolute'])}({a})",
            f"np.{rng.choice(['logical_and', 'logical_or', 'logical_xor'])}({a}, {s.other(shape)})",
            f"{a}.astype(bool)",
            f"bool({s.array(rng.choice([(), (1,)]))})",
            f"a = {s.array((3,), layout=0)}\nnp.add.at(a, [0, 0, 1], {rng.choice([s.element(), s.array((3,))])})",
            f"np.add.reduceat({s.array((4,))}, [0, 2])",
            f"{a} * {rng.choice(['2', '0', '-1', '3', 'True', 'np.int8(2)', 'np.uint64(1)', '1.5', v.array(rng, rng.choice(v.INTEGERS), v.broadcastable(rng, shape), 0)])}",
            f"{rng.choice(['2', '3', 'np.int8(2)'])} * {a}",
            f"{a} + {s.other(shape)}",
            f"a = {s.array(shape, layout=0)}\na += {s.other(shape)}",
        ]
    )


def printing(rng, s):
    shape = v.shape(rng, rng.choice([0, 1, 1, 2]), 4)
    a = s.array(shape)
    return rng.choice(
        [
            f"a = {a}\nrepr(a), str(a), a.tolist()",
            f"np.array2string({a}, separator=', ', max_line_width={rng.choice([20, 75])})",
            f"np.array_repr({a})",
            f"print({a})",
            f"a = {a}\npickle.loads(pickle.dumps(a, protocol={rng.choice([2, 4, 5])}))",
            f"a = {a}\n{rng.choice(['copy.copy(a)', 'copy.deepcopy(a)'])}",
            f"f = io.BytesIO()\nnp.save(f, {a}{rng.choice(['', ', allow_pickle=False'])})\nf.seek(0)\nnp.load(f, allow_pickle=True)",
            f"np.savetxt(io.StringIO(), {a}, fmt='%s')",
            f"a = {a}\na.tofile(path())",
            f"np.set_printoptions(threshold=3, edgeitems=1)\nrepr({s.array((5,), layout=0)})",
            f"'%s' % {a}",
            f"f'{{{a}}}'",
        ]
    )


FUNCTIONS = {
    "": "isalpha isdigit isspace isdecimal isnumeric isalnum islower isupper istitle str_len upper lower swapcase capitalize title strip lstrip rstrip",
    "text": "strip lstrip rstrip find rfind index rindex count startswith endswith partition rpartition add",
    "number": "multiply zfill center ljust rjust expandtabs slice",
}


def strings(rng, s):
    """The functions of np.strings when elements are missing."""
    shape = v.shape(rng, rng.choice([0, 1, 1, 1, 2]), 4)
    a = s.array(shape, rng.choice([0.3, 0]))
    arguments = rng.choice(list(FUNCTIONS))
    name = rng.choice(FUNCTIONS[arguments].split())
    module = v.mostly(rng, ["np.strings"], ["np.char"])
    other = s.other(shape)
    # Small ones, because these are also the lengths of the results.
    several = v.nested(rng, v.broadcastable(rng, shape), lambda: str(rng.randint(-2, 20)))
    numbers = v.mostly(rng, ["2", "5", "17", "0", "-1", f"np.array({several}, {rng.choice(['i8', 'i4', 'i1'])!r})"], ["None", "1.5", "-2**31 - 1", "2**62"])
    chosen = rng.random()
    if chosen < 0.08:
        return f"{module}.replace({a}, {other}, {s.other(shape)}{rng.choice(['', '', ', count=1', ', count=0', ', 2'])})"
    if chosen < 0.12:
        return f"{module}.mod({a}, {rng.choice(['1', '(1,)', repr('x'), s.element()])})"
    if chosen < 0.18:
        return f"{module}.{rng.choice(['encode', 'decode', 'translate', 'splitlines', 'split', 'join', 'rsplit'])}({a}{rng.choice(['', ', ' + repr('utf-8'), ', ' + s.element()])})"
    if arguments == "text":
        bounds = f", {rng.randint(-3, 3)}{rng.choice(['', f', {rng.randint(-3, 9)}', ', None'])}" if name in ("find", "rfind", "index", "count", "startswith") and rng.random() < 0.4 else ""
        if rng.random() < 0.1:
            a, other = other, a
        return f"{module}.{name}({a}, {other}{bounds})"
    if arguments == "number":
        fill = ""
        if name in ("center", "ljust", "rjust") and rng.random() < 0.5:
            fill = f", {rng.choice([repr('*'), repr('*'), repr('é'), repr('ab'), repr(''), s.element(), s.other(shape)])}"
        elif name == "slice" and rng.random() < 0.6:
            fill = f", {rng.randint(-4, 9)}{rng.choice(['', ', -1', ', 2', ', 0'])}"
        return f"{module}.{name}({a}, {numbers}{fill})"
    return f"{module}.{name}({a})"


def programs(rng, s):
    """Several statements in a row that change the same arrays, which may share their memory."""
    n = rng.choice([1, 2, 3, 3, 4])
    shape = rng.choice([(n,), (n,), (n, n)])
    views = ["a", "a[:]", "a[::-1]", "a.T", "a.reshape(-1).reshape(a.shape)", "a.view()", "a[..., ::-1]"]
    # NumPy's ufunc.at writes to read-only arrays, so there are none.
    a, b = s.array(shape, layout=0.2, writeable=True), s.array(shape, writeable=True)
    lines = [f"a = {a}", f"b = {rng.choice([b, b, f'np.array({s.other(shape)})', rng.choice(views)])}"]
    for _ in range(rng.randint(2, 7)):
        x, y = rng.sample("ab", 2)
        element, word, mask = s.element(), s.element(0.02), v.array(rng, "?", shape, 0)
        index = v.mostly(rng, ["0", "-1", "...", ":", "1:", "::2", f"[{n - 1}, 0]", mask], [str(n), "[]"])
        name = rng.choice(["upper", "lower", "strip", "title", "swapcase"])
        lines.append(
            v.mostly(
                rng,
                [
                    f"{x}[...] = {y}", f"{x}[{index}] = {element}", f"{x}[{index}] = {y}[{index}]", f"{x}.fill({element})", f"{x}[0], {x}[-1] = {x}[-1], {x}[0]",
                    f"{x}[[0, -1]] = {x}[[-1, 0]]", f"{x} += {word}", f"{x} += {y}", f"np.add({x}, {y}, out={rng.choice('ab')})", f"np.maximum({x}, {y}, out={y})",
                    f"{x}.sort()", f"{x} = {x}.copy()", f"{x} = {y}[:]", f"np.copyto({x}, {y}, where={mask})", f"np.putmask({x}, {mask}, {y})", f"np.put({x}, [0, -1], {y})",
                    f"{x} = np.strings.{name}({x})", f"{x} = np.strings.replace({x}, 'a', {'x' * rng.choice([0, 3, 20])!r})", f"{x} = np.strings.add({y}, {word})",
                    f"{x} = {x} * {rng.choice([0, 1, 2, 9])}", f"{x} = np.where({mask}, {x}, {y})", f"{x} = np.roll({x}, 1)", f"{x}.partition(0)", f"c = {x}.tolist()",
                    f"for e in np.nditer({x}, ['refs_ok'], ['readwrite']):\n    e[...] = {element}", f"for e in np.nditer({x}, ['refs_ok', 'buffered'], ['readwrite']):\n    e[...] = str(e) + '+'",
                    f"c = list(np.nditer({x}, ['refs_ok', 'buffered'], [{rng.choice(['readwrite', 'readonly'])!r}], [{rng.choice(['T', 'O', 'U9'])!r}], casting='unsafe'))",
                    f"{x} = np.frompyfunc(lambda e: e, 1, 1)({x}.astype(object)).astype({x}.dtype)", f"{x} = np.concatenate([{x}, {y}])[:{n}]", f"{x} = {x}.astype(object).astype({x}.dtype)",
                    f"{x}.flat[{rng.choice(['0', '1:', '::2'])}] = {element}", f"np.add.at({x}, [0, 0], {word})", f"{x} = np.take({x}, [0] * {n}, axis=0)", f"{x} = {x}.astype('T')",
                ],
                [f"{x}.resize({n + 1})", f"{x} = np.resize({x}, ({n},))", f"del {x}", f"np.random.default_rng(1).shuffle({x})", f"{x} = {x}.astype('U3')"],
                0.03,
            )
        )  # fmt: skip
    return "\n".join(lines)


def case(rng):
    makers = [comparisons, ordering, casts, dtypes, manipulation, elements, reductions, printing, strings, programs]
    s = Source(rng)
    maker = rng.choices(makers, [4, 4, 7, 4, 4, 4, 4, 3, 6, 5])[0]
    return s.finish(maker(rng, s))
