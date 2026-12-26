"""Structured arrays: their fields and elements, `np.rec` and `numpy.lib.recfunctions`.

* `fields`: reading and writing one or several fields of arrays
* `elements`: scalars of structured and other void dtypes, ``np.void`` and ``np.record``
* `whole_arrays`: assignments, comparisons and conversions between structured dtypes
* `making_records`, `using_records`: ``np.rec``, ``np.recarray`` and ``np.record``
* `functions`: ``numpy.lib.recfunctions``
"""

import values as v

SIMPLE = ["?", "i1", "u1", "i2", "i4", "i8", "u8", "f2", "f4", "f8", "c8", "c16", ">i4", ">f8"]
OTHER = ["S1", "S3", "U2", "O", "V3", "M8[s]", "m8[D]", ">U1"]
NAMES = ["a", "b", "c", "d", "x", "é", "f0", "shape", "a b"]


def case(rng):
    [make] = rng.choices(
        [fields, elements, whole_arrays, making_records, using_records, functions], [22, 16, 16, 12, 12, 22]
    )
    return make(rng)


class Structure:
    """A structured dtype: ``fields`` are tuples of name, dtype and shape, ``text`` is the source code."""

    def __init__(self, rng, kinds=None, depth=0, plain=False):
        kinds = kinds or (SIMPLE if rng.random() < 0.6 else SIMPLE + OTHER)
        names = rng.sample(NAMES[:5] if plain or rng.random() < 0.8 else NAMES, rng.choice([1, 2, 2, 2, 3, 3, 4]))
        self.fields = []
        for name in names:
            chosen = rng.random()
            if chosen < 0.12 and depth < 2 and not plain:
                self.fields.append((name, Structure(rng, kinds, depth + 1), ()))
            else:
                shape = rng.choice([(2,), (1,), (2, 2), (0,)]) if 0.12 < chosen < 0.24 and not plain else ()
                self.fields.append((name, rng.choice(kinds), shape))
        self.names = names
        self.text = self.source(rng, plain)

    def source(self, rng, plain):
        def kind(field):
            return field.text if isinstance(field, Structure) else repr(field)

        def item(name, dtype, shape):
            name = f"({('T' + name)!r}, {name!r})" if rng.random() < 0.04 and not plain else repr(name)
            return f"({name}, {kind(dtype)}{f', {shape}' if shape else ''})"

        items = f"[{', '.join(item(*field) for field in self.fields)}]"
        chosen = rng.random()
        inner = [kind for _, kind, _ in self.fields if isinstance(kind, Structure)]
        # Nothing is ever written to the space between fields, so that its contents are left to chance.
        self.has_gaps = not plain and chosen >= 0.6 or any(kind.has_gaps for kind in inner)
        if plain or chosen < 0.6:
            return items
        if chosen < 0.8:
            return f"np.dtype({items}, align=True)"
        # Fields at any place, with space between them.
        formats = [f"({kind(dtype)}, {shape})" if shape else kind(dtype) for _, dtype, shape in self.fields]
        offsets = [40 * i + rng.choice([0, 1, 4, 8]) for i in range(len(formats))]
        if chosen > 0.9:
            offsets.reverse()
        return (
            f"np.dtype({{'names': {self.names}, 'formats': [{', '.join(formats)}], 'offsets': {offsets}, "
            f"'itemsize': {40 * len(formats) + rng.choice([0, 1, 40])}}})"
        )

    def element(self, rng):
        """A tuple with values for all fields."""

        def one(kind):
            return kind.element(rng) if isinstance(kind, Structure) else v.element(rng, kind)

        return f"({', '.join(v.nested(rng, shape, lambda kind=kind: one(kind)) for _, kind, shape in self.fields)},)"

    def array(self, rng, shape, layout=0.4):
        text = f"np.zeros({shape}, {self.text})"
        if 0 not in shape and rng.random() < 0.9:
            text = f"np.array({v.nested(rng, shape, lambda: self.element(rng))}, {self.text})"
        return v.laid_out(rng, text, shape, layout)

    def name(self, rng):
        return rng.choice(self.names)

    def some_names(self, rng):
        names = rng.sample(self.names, rng.randint(1, len(self.names)))
        return rng.choice([names, names, names, names[:1] * 2, [*names, "nope"], []]) if rng.random() < 0.2 else names


def shape_of(rng):
    return v.shape(rng, rng.choice([0, 1, 1, 1, 2, 2]), 3)


def rewritten(rng, structure):
    """Another dtype with as many fields."""
    fields = [(rng.choice(NAMES[:5]) if rng.random() < 0.2 else name, rng.choice(SIMPLE), shape) for name, _, shape in structure.fields]
    if len({name for name, *_ in fields}) < len(fields):
        fields = [(name, *rest) for name, (_, *rest) in zip(structure.names, fields)]
    return repr([field if field[2] else field[:2] for field in fields])


# Fields and elements -----------------------------------------------------------


def fields(rng):
    """``a['x']`` and ``a[['x', 'y']]``, reading and writing."""
    structure = Structure(rng)
    shape = shape_of(rng)
    a = f"a = {structure.array(rng, shape)}\n"
    name, names = repr(structure.name(rng)), repr(structure.some_names(rng))
    other = Structure(rng)
    x = v.odd(rng) if rng.random() < 0.1 else v.number(rng) if rng.random() < 0.5 else v.array(rng, rng.choice(SIMPLE), v.broadcastable(rng, shape))
    return a + rng.choice([
        f"b = a[{name}]\nb.base is a, b.dtype",
        f"b = a[{names}]\nb.base is a, b.dtype",
        f"b = a[{names}]\nb[:1][...] = b[:1][::-1]",
        f"a[{name}] = {x}",
        f"a[{name}][...] = {x}",
        f"a[{name}] += {x}",
        f"a[{names}] = {x}",
        f"a[{names}] = a[{structure.some_names(rng)}]",
        f"a[{names}] = {structure.element(rng)}",
        f"a[{names}] = {other.array(rng, shape)}",
        f"a[{names}].copy(), a[{names}].tolist()",
        f"a[..., None][{name}], a[{name}][..., None]",
        f"a[{name}].dtype, a.dtype[{name}], a.dtype[{names}]",
        f"a.getfield(a.dtype[{name}], a.dtype.fields[{name}][1])",
        f"a.setfield({x}, a.dtype[{name}], a.dtype.fields[{name}][1])",
        f"a.getfield({v.dtype(rng)}, {'-1' if structure.has_gaps else rng.randint(-1, 9)})",
        f"a[{v.odd(rng)}, {name}]",
        f"a[:1][{names}][{name}]",
        f"a.view({'(np.record, a.dtype)' if structure.has_gaps else rewritten(rng, structure)})",
        f"a.dtype.names = {v.maybe_odd(rng, repr(tuple(rng.sample(NAMES, len(structure.names)))), 0.2)}\na",
    ])  # fmt: skip


def elements(rng):
    """Scalars of void dtypes. Those of structured ones are views."""
    structure = Structure(rng)
    if rng.random() < 0.2:
        size = rng.randint(0, 5)
        made = rng.choice([
            f"np.void({size})", f"np.void({bytes(range(size))!r})", "np.void('abc')", "np.void(np.arange(2))", "np.void(-1)",
            f"np.void({structure.element(rng)}, {structure.text})", f"np.void({v.odd(rng)}, {structure.text})",
            f"np.void({v.odd(rng)})", f"np.void({v.number(rng)}, 'V{size}')", f"np.void({v.odd(rng)}, dtype={v.odd(rng)})",
            f"np.void(b'abc', {v.dtype(rng, v.OTHERS)})", "np.void(b'ab', 'V4')", f"np.void({v.odd(rng)}, 'V3')",
        ])  # fmt: skip
        if rng.random() < 0.3:
            made = made.replace("np.void", "np.record", 1)
        return f"s = {made}\ns, s.item(), s.dtype, repr(s), str(s), s == s, attempt(hash, s), attempt(len, s), attempt(lambda: s[0])"
    shape = (3,) if rng.random() < 0.8 else ()
    a = structure.array(rng, shape)
    n = len(structure.names)

    def step():
        name = rng.choice([repr(structure.name(rng)), repr(structure.some_names(rng)), str(rng.randint(-n - 1, n)), v.odd(rng)])
        index = rng.choice([repr(structure.name(rng)), str(rng.randrange(-n, n)), v.integer(rng, rng.randrange(n)), v.odd(rng)])
        x = rng.choice([v.odd(rng), v.number(rng), structure.element(rng), "s[0]"])
        return rng.choice([
            f"attempt(lambda: s[{name}])", f"attempt(lambda: s[{name}])", f"attempt(s.__setitem__, {index}, {x})",
            f"attempt(s.__setitem__, {index}, {x})", f"attempt(s.__setitem__, {names}, {x})", "len(s)", "s.item()", "s.tolist()",
            "list(s)", "repr(s)", "str(s)", "s.dtype", "attempt(hash, s)", "s == a[1]", "s == s.item()", "s != s", "s.copy()",
            "attempt(lambda: s < s)", "np.asarray(s)", "s.base is a", "s.flags.writeable", "bytes(s) == s.tobytes()",
            f"attempt(s.astype, {rewritten(rng, structure)})", "s.squeeze()", "s[()]", "s[...]", "s[None]", "s.view()",
            f"attempt(s.getfield, 'i1', {-1 if structure.has_gaps else rng.randint(0, 3)})", f"attempt(s.setfield, 1, 'i1', {rng.randint(0, 3)})",
            "attempt(s.setflags, True)", "attempt(lambda: s.nope)", "a[1].item() == a[1]", "type(s)(s)", "s.real",
        ])  # fmt: skip

    names = repr(structure.some_names(rng))
    return f"a = {a}\ns = a[{'1' if shape else '()'}]\n[{', '.join(step() for _ in range(rng.randint(1, 5)))}]"


def whole_arrays(rng):
    """Arrays with different structured dtypes: assignment, comparison, conversion."""
    structure = Structure(rng)
    other = structure if rng.random() < 0.4 else Structure(rng)
    shape = shape_of(rng)
    a, b = structure.array(rng, shape), other.array(rng, v.broadcastable(rng, shape))
    target = rewritten(rng, structure)
    names = structure.some_names(rng)
    index = rng.choice(["0", "...", "::-1", "[0, 0]", "None", "()", ":1", "[True] + [False] * (len(a) - 1)"])
    x = rng.choice([structure.element(rng), "b", "b", "a", "a[::-1]", v.number(rng), v.odd(rng), f"[{structure.element(rng)}]", "b.tolist()"])
    text = f"a = {a}\nb = {b}\n"
    return text + rng.choice([
        f"a[{index}] = {x}",
        f"a[{index}] = {x}",
        f"a[{index}]",
        "a == b",
        "a != b",
        f"a == {x}",
        f"a {rng.choice(['<', '+', '&'])} b",
        f"a.astype({target})",
        f"a.astype({target}, casting={rng.choice(['no', 'equiv', 'safe', 'same_kind', 'unsafe'])!r})",
        f"a.astype({v.dtype(rng)})",
        f"np.array({v.array(rng, rng.choice(SIMPLE), shape)}, a.dtype)",
        f"np.can_cast(a.dtype, {target}, {rng.choice(['safe', 'same_kind', 'equiv'])!r})",
        "np.promote_types(a.dtype, b.dtype)",
        "np.concatenate([a.ravel(), b.ravel()])",
        "np.where([True, False], a.ravel()[:1], b.ravel()[:1])",
        "a.tolist()",
        "str(a), repr(a)",
        "a.copy(), a.T, a.ravel('F'), a.flatten()",
        f"np.sort(a, order={rng.choice([names, repr(structure.name(rng)), None])})",
        f"np.argsort(a.ravel(), order={names}, kind='stable')",
        "np.unique(a)",
        "a.fill(b[()] if b.ndim == 0 else b.flat[0])",
        "a.nonzero()",
        "a.byteswap()",
        "a.newbyteorder() if hasattr(a, 'newbyteorder') else a.view(a.dtype.newbyteorder())",
        "np.empty_like(a).dtype, np.zeros_like(a), np.ones_like(a)",
        "a.take([0, 0]), a.repeat(2)",
        "np.array([a, a]), np.array([a.tolist()], a.dtype)",
        "a.item(0), a.flat[0]",
    ])  # fmt: skip


# numpy.rec ---------------------------------------------------------------------


def format_arguments(rng, structure):
    """The dtype as an argument or in the older way with formats, names and titles."""
    if rng.random() < 0.6:
        return f"dtype={structure.text}"
    formats = [kind for _, kind, _ in structure.fields if isinstance(kind, str)] or ["i4"]
    text = repr(formats) if rng.random() < 0.6 else repr(", ".join(formats))
    names = rng.choice([structure.names, ", ".join(structure.names), "a,b", ["a", "a"], [], [1, 2]])
    titles = rng.choice([[f"t{i}" for i in range(len(formats))], [], "x, y", ["a"], [None]])
    return f"formats={v.maybe_odd(rng, text)}" + v.keywords(
        rng,
        names=(0.7, repr(names)),
        titles=(0.2, repr(titles)),
        aligned=(0.2, "True"),
        byteorder=(0.2, repr(rng.choice(["<", ">", "=", "S", "big", "x"]))),
    )


def making_records(rng):
    structure = Structure(rng, plain=rng.random() < 0.6)
    shape = rng.choice([(1,), (2,), (3,), (2, 2), (0,), ()])
    kinds = [kind if isinstance(kind, str) else "i4" for _, kind, _ in structure.fields]
    columns = f"[{', '.join(v.maybe_odd(rng, v.array(rng, kind, shape), 0.02) for kind in kinds)}]"
    rows = f"[{', '.join(structure.element(rng) for _ in range(rng.randint(0, 3)))}]"
    arguments = format_arguments(rng, structure)
    names = rng.choice([repr(structure.names), repr(",".join(structure.names)), "None"])
    given = v.keywords(rng, shape=(0.2, rng.choice([str(shape), "2", "0", "None", "-1"])))
    data = f"np.zeros(3, {structure.text}).tobytes()"
    strides = tuple(rng.choice([0, 100, 100, -8]) for _ in shape)
    placed = v.keywords(rng, offset=(0.3, "8"), strides=(0.3, str(strides)), order=(0.2, "'F'"))
    return rng.choice([
        f"np.rec.fromarrays({columns}, {arguments}{given})",
        f"np.rec.fromarrays({columns}, names={names}{given})",
        f"np.rec.fromarrays({columns}{given})",
        f"np.rec.fromrecords({rows}, {arguments}{given})",
        f"np.rec.fromrecords({rows}, names={names})",
        f"np.rec.fromrecords({rows}{given})",
        f"np.rec.fromrecords([[1, 2.5, 'a'], [3, 4, 'b']], {arguments})",
        f"np.rec.fromstring({data}, {arguments}{given}{v.keywords(rng, offset=(0.2, '1'))})",
        f"np.rec.fromfile(path({data}), {arguments}{given}{v.keywords(rng, offset=(0.2, '1'))})",
        f"np.rec.array({rows}, {arguments}{given})",
        f"np.rec.array({columns}, {arguments}{given})",
        f"np.rec.array({data}, {arguments}{given})",
        f"np.rec.array({structure.array(rng, shape)}{v.keywords(rng, copy=(0.3, 'False'), names=(0.1, names))})",
        f"np.rec.array({v.odd(rng)}, {arguments}{given})",
        f"np.recarray({shape}, {arguments}, buf=bytearray(1000){placed})",
        f"np.rec.array(None, {arguments}, shape=0{placed})",
        f"np.rec.array({data}, {arguments}{given}{v.keywords(rng, offset=(0.5, '2'), strides=(0.2, '(1,)'))})",
        f"np.rec.format_parser({v.maybe_odd(rng, repr(kinds))}, {names}, {rng.choice(['None', '[]', repr(['t1', 't2'])])}{v.keywords(rng, aligned=(0.4, 'True'), byteorder=(0.3, repr('>')))}).dtype",
        f"np.rec.find_duplicate({[rng.choice('abc') for _ in range(5)]})",
    ])  # fmt: skip


def using_records(rng):
    """Attributes of record arrays and of their elements."""
    structure = Structure(rng, plain=rng.random() < 0.5)
    shape = rng.choice([(1,), (2,), (3,), (2, 2), (0,)])
    r = structure.array(rng, shape, layout=0.2)
    make = rng.choice([f"np.rec.array({r})", f"{r}.view(np.recarray)", f"{r}.view((np.record, {structure.text})).view(np.recarray)"])
    subject = rng.choice(["r", "r", "s"])

    def step():
        name = structure.name(rng) if rng.random() < 0.85 else rng.choice(["nope", "dtype", "field", "_x", "pprint", "names"])
        x = rng.choice([v.odd(rng), v.number(rng), structure.element(rng)])
        index = rng.choice([repr(structure.name(rng)), repr(structure.some_names(rng)), "0", "-1", ":1", "[0]", "...", "()", v.odd(rng)])
        return rng.choice([
            f"attempt(getattr, {subject}, {name!r})", f"attempt(getattr, {subject}, {name!r})", f"attempt(setattr, {subject}, {name!r}, {x})",
            f"attempt(lambda: {subject}[{index}])", f"attempt({subject}.__setitem__, np.s_[{index}], {x})", f"attempt(repr, {subject})",
            f"attempt(str, {subject})", f"attempt(r.field, {rng.choice([repr(name), '0', '-1', '9'])})", f"attempt(r.field, 0, {x})",
            "attempt(s.pprint)", f"{subject}.dtype", "attempt(setattr, r, 'dtype', 'i4')", f"attempt(setattr, r, 'dtype', {rewritten(rng, structure)})",
            f"{subject}.copy()", "r.view(np.ndarray)", "attempt(lambda: r == r)", "type(r[:1])", f"attempt(delattr, {subject}, {name!r})",
            "s.item()", "r.tolist()", f"attempt(r.view, {'np.matrix' if structure.has_gaps else repr('V1')})", "r.ravel()", f"attempt(np.sort, r, order={structure.names!r})", "vars(r)",
        ])  # fmt: skip

    return f"r = {make}\ns = r.ravel()[0] if r.size else None\n[{', '.join(step() for _ in range(rng.randint(1, 4)))}]"


# numpy.lib.recfunctions --------------------------------------------------------


def masked(call):
    """A call that may return a masked array. What is behind a mask is left to chance."""
    return f"(lambda x: (type(x), np.ma.getmaskarray(x), np.ma.filled(x)))({call})"


def functions(rng):
    structure, other = (Structure(rng, plain=rng.random() < 0.6) for _ in range(2))
    shape = rng.choice([(1,), (2,), (3,), (3,), (0,), (2, 2)])
    a, b = structure.array(rng, shape, 0.2), other.array(rng, shape if rng.random() < 0.6 else (rng.randint(0, 4),), 0.2)
    if rng.random() < 0.08:
        a = f"np.ma.array({a}, mask={rng.choice(['False', f'np.ones({shape}, bool)'])})"
    name, names = structure.name(rng), structure.some_names(rng)
    output = v.keywords(rng, usemask=(0.4, rng.choice(["True", "False"])), asrecarray=(0.2, "True"))
    kinds = [kind if isinstance(kind, str) else "i4" for _, kind, _ in structure.fields]
    data = v.array(rng, rng.choice(SIMPLE), shape if rng.random() < 0.8 else (rng.randint(0, 4),), 0.2)
    new = v.maybe_odd(rng, rng.choice(["'new'", "['new']", repr(name), "['n1', 'n2']"]))
    casting = v.keywords(rng, casting=(0.3, repr(rng.choice(["safe", "same_kind", "unsafe", "no"]))), copy=(0.3, "True"))
    mapping = v.maybe_odd(rng, repr({old: old + "2" for old in names}))
    target = v.maybe_odd(rng, rewritten(rng, structure))
    text = f"rfn = np.lib.recfunctions\na = {a}\nb = {b}\n"
    keyed = f"[('k', 'i4'), ('v', {rng.choice(SIMPLE)!r})]"
    rows = f"a = np.array({[(rng.randint(0, 3), i) for i in range(3)]}, {keyed})\nb = np.array({[(rng.randint(0, 3), i) for i in range(3)]}, {keyed})\n"
    join = v.keywords(
        rng,
        jointype=(0.8, repr(rng.choice(["inner", "outer", "leftouter", "x"]))),
        r1postfix=(0.2, "'_1'"),
        r2postfix=(0.2, "'_2'"),
        defaults=(0.1, repr({"v": 5})),
    )
    return text + rng.choice([
        masked(f"rfn.append_fields(a, {new}, {rng.choice([data, f'[{data}, {data}]'])}{v.keywords(rng, dtypes=(0.3, v.dtype(rng)), fill_value=(0.2, '7'))}{output})"),
        masked(f"rfn.append_fields(a, {new}, {data}{output})"),
        f"rfn.rec_append_fields(a, {new}, {data}{v.keywords(rng, dtypes=(0.3, v.dtype(rng)))})",
        masked(f"rfn.drop_fields(a, {names}{output})"),
        masked(f"rfn.drop_fields(a, {name!r}{output})"),
        f"rfn.rec_drop_fields(a, {names})",
        f"rfn.rename_fields({'rfn.repack_fields(a, recurse=True)' if structure.has_gaps else 'a'}, {mapping})",
        masked(f"rfn.merge_arrays({rng.choice(['(a, b)', 'a', '(a, [1, 2])', f'({data}, a)', '[a]'])}{v.keywords(rng, flatten=(0.5, 'True'), fill_value=(0.2, '3'))}{output})"),
        masked(f"rfn.stack_arrays({rng.choice(['(a, b)', 'a', '(a,)', '(a, a)'])}{v.keywords(rng, autoconvert=(0.3, 'True'))}{output})"),
        f"rfn.repack_fields({rng.choice(['a', 'a.dtype', f'a[{names}]'])}{v.keywords(rng, align=(0.5, 'True'), recurse=(0.5, 'True'))})",
        f"rfn.require_fields(a, {target})",
        "rfn.assign_fields_by_name(a, b)",
        f"rfn.assign_fields_by_name(a, a[{names}]{v.keywords(rng, zero_unassigned=(0.5, 'False'))})",
        f"rfn.structured_to_unstructured(a{v.keywords(rng, dtype=(0.4, v.dtype(rng)))}{casting})",
        f"rfn.structured_to_unstructured(a[{names}]{casting})",
        f"rfn.unstructured_to_structured({v.array(rng, rng.choice(SIMPLE), (*shape, len(kinds)))}{v.keywords(rng, dtype=(0.6, structure.text), names=(0.2, repr(structure.names)), align=(0.2, 'True'))}{casting})",
        f"rfn.apply_along_fields(np.{rng.choice(['mean', 'max', 'sum'])}, a)",
        "rfn.recursive_fill_fields(a, np.zeros(len(a) + 1, a.dtype))",
        f"rfn.find_duplicates(np.ma.array(np.repeat(a.ravel(), 2)){v.keywords(rng, key=(0.3, repr(name)), ignoremask=(0.3, 'False'), return_index=(0.4, 'True'))})",
        "rfn.get_names(a.dtype), rfn.get_names_flat(a.dtype), rfn.flatten_descr(a.dtype), rfn.get_fieldstructure(a.dtype)",
        rows + masked(f"rfn.join_by('k', a, b{join}{output})"),
        rows + f"rfn.rec_join('k', a, a[:2]{join})",
    ])  # fmt: skip
