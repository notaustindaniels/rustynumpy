"""Iterators over several arrays, and views that show an array in another shape.

* `reading`, `writing`: loops with ``np.nditer``, with all kinds of flags and arguments
* `stepping`: all attributes and methods of ``np.nditer`` in any order
* `nested`: ``np.nested_iters``
* `broadcasting`: ``np.broadcast``, ``broadcast_to``, ``broadcast_arrays``, ``broadcast_shapes``
* `strided`: ``as_strided`` and ``sliding_window_view``

Nothing here may look at an output before it has been written to: buffers and new arrays
have whatever was in the memory.
"""

import dataclasses
import math

import values as v


def case(rng):
    [make] = rng.choices([reading, writing, stepping, nested, broadcasting, strided], [18, 20, 24, 12, 14, 12])
    return make(rng)


# Constructing iterators --------------------------------------------------------


@dataclasses.dataclass
class Operand:
    text: str  # The source code of the array, or None for a new one.
    dtype: str
    flags: list
    axes: list  # For each axis of the iterator the one of the operand, or -1.
    shape: tuple = ()

    @property
    def is_read(self):
        return "readonly" in self.flags or "readwrite" in self.flags

    @property
    def is_written(self):
        return "readonly" not in self.flags

    @property
    def is_number(self):
        return isinstance(self.dtype, str) and self.dtype.lstrip("<>") in v.NUMBERS


GLOBAL_FLAGS = """
    buffered c_index f_index multi_index common_dtype delay_bufalloc external_loop grow_inner
    growinner ranged refs_ok reduce_ok zerosize_ok copy_if_overlap
""".split()
OPERAND_FLAGS = """
    readonly readwrite writeonly copy updateifcopy nbo aligned contig allocate no_subtype virtual
    no_broadcast arraymask writemasked overlap_assume_elementwise
""".split()
CASTING = ["'no'", "'equiv'", "'safe'", "'same_kind'", "'same_kind'", "'unsafe'"]
# Added to the number of an axis in ``op_axes``, this says that there is a reduction along it.
REDUCTION = 1 << 30


class Iterator:
    """Random arguments of ``np.nditer``, most of which go together.

    `level` tells how much of the iteration the flags have to allow: with "steps", nothing
    but the attributes and methods is used, so any flags will do.
    """

    def __init__(self, rng, modes, wrong=0.06):
        self.rng = rng
        self.shape = v.shape(rng, rng.choice([0, 1, 1, 2, 2, 2, 3, 3, 4]), 3 if rng.random() < 0.85 else 6)
        if rng.random() < 0.01:
            self.shape = (1,) * rng.randint(28, 60) + self.shape
        self.remapped = rng.random() < 0.2
        self.converts = rng.random() < 0.35  # Whether there are op_dtypes.
        self.is_picky = rng.random() < 0.3
        self.operands = [self.operand(mode) for mode in modes]
        if self.shape and rng.random() < 0.1:
            # If this makes the strides of all operands negative, NumPy starts at the end of the axis.
            axis = rng.randrange(len(self.shape))
            for op in self.operands:
                if op.text is not None and op.axes[axis] >= 0:
                    op.text = f"np.flip({op.text}, {op.axes[axis]})"
        # Without op_dtypes, new arrays get the common dtype of the other operands, if there is one.
        is_new = [op.text is None for op in self.operands]
        if all(is_new) or any(is_new) and not all(op.is_number for op in self.operands):
            self.converts |= rng.random() < 0.9
        self.flags = self.global_flags(wrong)
        self.wrong = wrong
        if self.converts and "buffered" not in self.flags and rng.random() < 0.9:
            for op in self.operands:
                if op.text is not None:
                    op.flags.append("updateifcopy" if op.is_written else "copy")

    def operand(self, mode):
        rng = self.rng
        dtype = rng.choice(v.NUMBERS if rng.random() < 0.75 else [*v.OTHERS, "T", *v.STRUCTS])
        dtype = v.swapped(rng, dtype)
        flags = [mode]
        shape = v.broadcastable(rng, self.shape)
        axes = [-1] * (len(self.shape) - len(shape)) + list(range(len(shape)))
        if self.remapped:
            # The axes of the operand in any order, and some missing.
            is_output = mode == "writeonly" and rng.random() < 0.9
            count = len(self.shape) if is_output else rng.randint(0, len(self.shape))
            chosen = rng.sample(range(len(self.shape)), count)
            shape = tuple(1 if rng.random() < 0.15 and not is_output else self.shape[i] for i in chosen)
            axes = [chosen.index(i) if i in chosen else -1 for i in range(len(self.shape))]
        elif mode != "readonly" and rng.random() < (0.7 if mode == "readwrite" else 0.95):
            shape, axes = self.shape, list(range(len(self.shape)))
        if self.is_picky:
            others = ("nbo", "aligned", "contig", "no_broadcast", "overlap_assume_elementwise")
            flags += [flag for flag in others if rng.random() < 0.2]
        if rng.random() < 0.1:
            flags.append("copy" if (mode == "readonly") == (rng.random() < 0.95) else "updateifcopy")
        if mode == "allocate" or (mode == "writeonly" and rng.random() < 0.35):
            flags = ["writeonly", "allocate", *(["no_subtype"] if rng.random() < 0.2 else [])]
            axes = list(range(len(self.shape)))
            if self.remapped:
                rng.shuffle(axes)
            return Operand(None, dtype, flags, axes)
        text = v.array(rng, dtype, shape, writeable=mode != "readonly" and rng.random() < 0.95)
        if rng.random() < 0.05:
            text = f"{text}.view(Subclass)"
        return Operand(text, dtype, flags, axes, shape)

    def global_flags(self, wrong):
        rng = self.rng
        flags = rng.choice([
            [], [], [], ["multi_index"], ["multi_index"], ["c_index"], ["f_index"], ["multi_index", "c_index"],
            ["multi_index", "f_index"],
        ])  # fmt: skip
        flags = list(flags)
        if "c_index" not in flags and "f_index" not in flags:
            if rng.random() < (0.8 if self.converts else 0.45):
                flags.append("buffered")
                flags += [flag for flag in ("grow_inner", "delay_bufalloc") if rng.random() < 0.15]
            if "multi_index" not in flags and rng.random() < 0.45:
                flags.append("external_loop")
            if rng.random() < 0.15:
                flags.append("ranged")
        numbers = all(op.is_number for op in self.operands)
        if any(op.text for op in self.operands) and rng.random() < (0.2 if "buffered" in flags and numbers else 0.03):
            flags.append("common_dtype")
        if rng.random() < 0.12:
            flags.append("copy_if_overlap")
        # Flags of operands that are of no use without buffers, unless they allow copies.
        picky = any({"nbo", "aligned", "contig"} & {*op.flags} for op in self.operands)
        if picky and "c_index" not in flags and "f_index" not in flags and rng.random() < 0.85:
            flags += [flag for flag in ("buffered",) if flag not in flags]
        needed = ["zerosize_ok"] if 0 in self.shape else []
        if any(op.is_written for op in self.operands):
            needed.append("reduce_ok")
        needed.append("refs_ok")
        flags += [flag for flag in needed if rng.random() < 1 - wrong]
        if rng.random() < wrong / 2:
            flags.append(rng.choice([*GLOBAL_FLAGS, "nope", ""]))
        if {"buffered", "ranged"} & {*flags}:
            # NumPy does not advance an index if there are buffers, and uses memory that does not
            # belong to it if the iterator is ranged.
            flags = [flag for flag in flags if flag not in ("c_index", "f_index")]
        rng.shuffle(flags)
        return flags

    @property
    def may_lose_axes(self):
        """Whether the iterator may leave out some axes of the operands.

        Without one that has the length 0, NumPy visits memory outside of the arrays. There may be
        any number, but no object.
        """
        return 0 not in self.shape or all(op.is_number for op in self.operands)

    def names(self):
        return "abcdef"[: len(self.operands)]

    def arrays(self):
        """Statements that make the operands."""
        return "".join(f"{name} = {op.text}\n" for name, op in zip(self.names(), self.operands))

    def arguments(self):
        rng, wrong = self.rng, self.wrong
        ops = ", ".join(self.names())
        if len(self.operands) > 1 or rng.random() < 0.3:
            ops = f"[{ops}]"
        flags = [op.flags for op in self.operands]
        if rng.random() < wrong / 2:
            rng.choice(flags).append(rng.choice([*OPERAND_FLAGS, "nope"]))
        if len(flags) == 1 and rng.random() < 0.5:
            [flags] = flags
        dtypes = [self.requested_dtype(op) for op in self.operands]
        if rng.random() < 0.15:
            dtypes = dtypes[0]
        axes = [op.axes for op in self.operands]
        if rng.random() < 0.15:
            i = rng.randrange(len(axes))
            has_length_1 = [n >= 0 and self.operands[i].shape[n : n + 1] == (1,) for n in axes[i]]
            axes[i] = [n + REDUCTION * reduces for n, reduces in zip(axes[i], has_length_1)]
        if rng.random() < 0.15:
            axes[rng.randrange(len(axes))] = None
        if rng.random() < wrong / 2 and self.shape:
            chosen = rng.choice(axes)
            if chosen:
                chosen[rng.randrange(len(chosen))] = rng.choice([0, 1, 4, -2, REDUCTION, REDUCTION - 1])
        itershape = tuple(rng.choice([n, n, -1]) for n in self.shape)
        if rng.random() < wrong:
            itershape = v.shape(rng, largest=3)
        all_read = all(op.flags == ["readonly"] for op in self.operands)
        casting = "'unsafe'" if self.converts and rng.random() < 0.9 else rng.choice(CASTING)
        if rng.random() < wrong / 4:
            casting = "'same_value'"
        return ops + v.keywords(
            rng,
            flags=(0.98, v.maybe_odd(rng, repr(self.flags), wrong / 6)),
            op_flags=(0.3 if all_read else 1, v.maybe_odd(rng, repr(flags), wrong / 6)),
            op_dtypes=(self.converts, v.maybe_odd(rng, repr(dtypes), wrong / 3)),
            order=(0.4, rng.choice(["'C'", "'F'", "'A'", "'K'"])),
            casting=(0.97 if self.converts else 0.4, casting),
            op_axes=(1 if self.remapped else 0.05, v.maybe_odd(rng, repr(axes), wrong / 3)),
            itershape=(0.3 if self.remapped else 0.04, itershape),
            buffersize=(0.4, v.maybe_odd(rng, str(rng.choice([0, 1, 2, 3, 5, 8, 16, 100])), wrong / 2)),
        )

    def requested_dtype(self, op):
        rng = self.rng
        if op.text is None and (rng.random() < 0.7 or len(self.operands) == 1):
            return op.dtype
        if rng.random() < 0.3:
            return None
        code = str(op.dtype).lstrip("<>")
        writes_buffers = "buffered" in self.flags and any(o.is_written for o in self.operands)
        if op.is_read and writes_buffers and code[0] in "SUTO":
            # If reading an element fails, NumPy writes back whatever is in the buffers.
            return rng.choice([op.dtype, op.dtype, "O"])
        if code in v.NUMBERS and rng.random() < 0.9:
            return v.swapped(rng, rng.choice(v.NUMBERS))
        return v.swapped(rng, rng.choice([op.dtype, op.dtype, "i8", "f8", "c16", "f4", "O", "S5"]))

    def construct(self):
        return f"{self.arrays()}it = np.nditer({self.arguments()})\n"


# Loops -------------------------------------------------------------------------


def details(iterator):
    """An expression with the current elements that may be read, and where they are."""
    items = [f"it[{i}].copy()" for i, op in enumerate(iterator.operands) if op.is_read]
    items += [f"it.{name}" for name in ("multi_index",) if name in iterator.flags]
    items += ["it.index" for name in ("c_index", "f_index") if name in iterator.flags]
    if iterator.rng.random() < 0.3:
        items.append("it.iterindex")
    if iterator.rng.random() < 0.3:
        items.append("[(x.shape, x.strides, x.dtype, x.flags.num) for x in it[:]]")
    return f"({', '.join(items)},)" if items else "it.nop"


def reading(rng):
    iterator = Iterator(rng, ["readonly"] * rng.choice([1, 1, 2, 2, 3]))
    prepare = "it.reset()\n" if "delay_bufalloc" in iterator.flags else ""
    removes = "multi_index" in iterator.flags and not {"buffered", "c_index", "f_index"} & {*iterator.flags}
    if rng.random() < (0.4 if removes else 0.01) and iterator.shape and iterator.may_lose_axes:
        prepare += f"it.remove_axis({rng.randrange(len(iterator.shape))})\n"
    return f"{iterator.construct()}{prepare}[{details(iterator)} for _ in it]"


def writing(rng):
    """Writes to all elements of the outputs."""
    modes = ["readonly"] * rng.choice([0, 1, 1, 1, 2, 2, 4])
    modes += rng.choices(["readwrite", "writeonly", "allocate"], k=rng.choice([1, 1, 2]))
    iterator = Iterator(rng, modes, wrong=0.04)
    if rng.random() < 0.12:
        add_mask(rng, iterator)
    lines = [f"seen.append({details(iterator)})"] if rng.random() < 0.5 else []
    readable = [i for i, op in enumerate(iterator.operands) if op.is_read]
    for i, op in enumerate(iterator.operands):
        if not op.is_written:
            continue
        if op.is_read and rng.random() < 0.4:
            changes = [f"it[{i}] = it[{i}]"]
            if op.is_number or rng.random() < 0.2:
                changes += [f"it[{i}][...] += it[{rng.choice(readable)}]", f"it[{i}][...] *= 2"]
            lines.append(rng.choice(changes))
        else:
            x = v.number_like(rng, op.dtype) if op.is_number and rng.random() < 0.8 else v.number(rng)
            if readable and rng.random() < 0.7:
                x = f"it[{rng.choice(readable)}]"
            lines.append(rng.choice([f"it[{i}] = {x}", f"it[{i}][...] = {x}"]))
    body = "\n        ".join(lines)
    start = "    it.reset()\n" if "delay_bufalloc" in iterator.flags else ""
    # NumPy frees the buffers at the end of the block. After it, `_` must not be used.
    text = f"{iterator.construct()}seen = []\nwith it:\n{start}    for _ in it:\n        {body}\n"
    if rng.random() < 0.15:
        text = text.replace("with it:", "if True:")
        return f"{text}[x.copy() for x in it.operands]\n"
    if any(op.text is None for op in iterator.operands):
        # After an error there may be anything in them.
        return text.replace(f"    for _ in it:\n", "    _outputs = it.operands\n    for _ in it:\n") + "outputs = _outputs\n"
    return text


def add_mask(rng, iterator):
    """Makes another operand the mask for writing to the others."""
    shape = iterator.shape
    text = v.array(rng, rng.choice(["?", "?", "?", "u1", "i8"]), v.broadcastable(rng, shape))
    axes = list(range(len(shape)))
    iterator.operands.insert(0, Operand(text, "?", ["readonly", "arraymask"], axes))
    for op in iterator.operands:
        if op.is_written:
            op.flags.append("writemasked")


# Single steps ------------------------------------------------------------------

ATTRIBUTES = """
    multi_index index iterindex iterrange shape ndim itersize nop dtypes finished has_index
    has_multi_index has_delayed_bufalloc iterationneedsapi
""".split()


def step(rng, iterator, name="it"):
    """An expression that uses something of an iterator, whatever comes of it."""
    ndim = len(iterator.shape)
    size = math.prod(iterator.shape)
    nop = len(iterator.operands)

    def position():
        return v.maybe_odd(rng, v.integer(rng, rng.randint(-1, size) if rng.random() < 0.2 else rng.randint(0, max(size - 1, 0))))

    def assigned():
        """Something to assign to an operand."""
        x = v.number(rng)
        return rng.choice([x, x, f"[{x}]", f"({x},)", f"[{x}, 1]", "[]", v.odd(rng)])

    chosen = rng.random()
    if chosen < 0.25:
        return f"attempt(getattr, {name}, {rng.choice(ATTRIBUTES)!r})"
    if chosen < 0.5:
        return rng.choice([f"attempt({name}.iternext)", f"attempt(next, {name}, 'end')", f"attempt({name}.reset)"])
    if chosen < 0.7:
        views = [i for i, op in enumerate(iterator.operands) if op.is_read]
        what = rng.choice(["(x.copy(), x.strides, x.flags.num)", "x.copy()"])
        if len(views) == nop:
            source = rng.choice([
                f"{name}[:]", f"{name}[{rng.randint(-3, 3)}:{rng.randint(-3, 3)}]", f"{name}.itviews", f"{name}.operands",
                f"({name}.value,)" if nop == 1 else f"{name}.value", f"reversed({name})",
            ])  # fmt: skip
            return f"attempt(lambda: [{what} for x in {source}])"
        return f"attempt(lambda: {name}[{rng.randint(-1, 4)}].dtype)"
    if chosen < 0.86:
        multi = tuple(rng.randrange(max(n, 1)) for n in iterator.shape)
        start, end = sorted(rng.randint(0, size) for _ in range(2))
        attribute, x = rng.choice([
            ("multi_index", v.maybe_odd(rng, str(multi), 0.1)),
            ("multi_index", str(tuple(n + rng.choice([0, 0, 0, 1, -1]) for n in multi))),
            ("index", position()),
            ("iterindex", position()),
            ("iterrange", v.maybe_odd(rng, f"({start}, {end})", 0.1)),
            ("iterrange", rng.choice([f"({end}, {start})", f"({start}, {end + 1})", f"(-1, {end})", "(0,)"])),
            (rng.choice(["value", "shape", "ndim", "foo"]), "1"),
        ])  # fmt: skip
        return f"attempt(setattr, {name}, {attribute!r}, {x})"
    if chosen < 0.94:
        changes = [f"attempt({name}.remove_multi_index)", f"(other := attempt({name}.copy)) and None"]
        if iterator.may_lose_axes:
            axis = rng.randint(-1 if rng.random() < 0.1 else 0, max(ndim - 1, 0))
            changes.append(f"attempt({name}.remove_axis, {v.maybe_odd(rng, str(axis))})")
        if "ranged" not in iterator.flags or "buffered" in iterator.flags:
            # Otherwise NumPy forgets where the range ends.
            changes.append(f"attempt({name}.enable_external_loop)")
        return rng.choice(changes)
    return rng.choice([
        f"len({name})",
        f"attempt({name}.__setitem__, {rng.choice(['0', '-1', '5', 'slice(None)', 'slice(0, 1)', v.odd(rng)])}, {assigned()})",
        f"attempt({name}.__setitem__, {rng.randrange(nop)}, {assigned()})",
        f"attempt({name}.__setitem__, slice(None), [{', '.join(assigned() for _ in range(nop))}])",
        f"attempt(delattr, {name}, {rng.choice(ATTRIBUTES[:4])!r})",
        f"attempt({name}.__getitem__, {rng.choice(['slice(None, None, 2)', '7', v.odd(rng)])}) and None",
        f"attempt({name}.__init__, [1, 2]) and None",
        f"attempt({name}.__enter__) is {name}",
        f"attempt({name}.close)",
    ])  # fmt: skip


def stepping(rng):
    modes = [rng.choice(["readonly", "readonly", "readwrite"]) for _ in range(rng.choice([1, 1, 2, 3]))]
    iterator = Iterator(rng, modes)
    if modes.count("readwrite") == 0 and rng.random() < 0.15:
        # Some of the texts are no numbers, so that the iterator may fail on the way.
        iterator.converts = True
        for op in iterator.operands:
            texts = rng.choices(["1", "20", "3.5", "x"], [6, 6, 1, 1], k=math.prod(op.shape))
            op.dtype, op.text = "S3", f"np.array({texts}, 'S3').reshape({op.shape})"
    steps = [step(rng, iterator) for _ in range(rng.randint(1, 7))]
    if "ranged" in iterator.flags and rng.random() < 0.6:
        start, end = sorted(rng.randint(0, math.prod(iterator.shape)) for _ in range(2))
        steps.insert(0, f"attempt(setattr, it, 'iterrange', ({start}, {end}))")
    if "delay_bufalloc" in iterator.flags:
        # Without this, NumPy moves iterators that have no buffers yet.
        steps.insert(0, "it.has_delayed_bufalloc, it.reset()")
    if any(".copy)" in text for text in steps):
        steps += [step(rng, iterator, "other") for _ in range(2)]
    text = ", ".join(steps)
    if ".close)" in text:
        # What an iterator has returned is in its memory, which NumPy frees.
        text = text.replace("'end')", "'end') is None")
    return f"{iterator.construct()}[{text}]"


def nested(rng):
    """``nested_iters`` with two or three levels."""
    iterator = Iterator(rng, [rng.choice(["readonly", "readonly", "readwrite"]) for _ in range(rng.choice([1, 1, 2, 2]))])
    shape = v.shape(rng, rng.choice([2, 2, 3, 3, 4]), 3)
    # The axes are those of the operands, so that all need the same number of them.
    for op in iterator.operands:
        if 0 in shape and not op.is_number:
            # NumPy reads elements for the inner iterators even though there are none.
            op.dtype = rng.choice(v.NUMBERS)
        op.text = v.array(rng, op.dtype, shape, writeable=op.is_written and rng.random() < 0.95)
    if 0 in shape and "zerosize_ok" not in iterator.flags and rng.random() < 0.9:
        iterator.flags.append("zerosize_ok")
    if rng.random() < 0.15:
        iterator.operands.append(Operand(None, "f8", ["readwrite", "allocate"], []))
    axes = list(range(len(shape)))
    if rng.random() < 0.3:
        rng.shuffle(axes)
    if rng.random() < 0.15 and 0 not in shape:
        # Without an axis of length 0, NumPy would iterate over memory outside of the array.
        axes.pop()
    cuts = sorted(rng.randint(0, len(axes)) for _ in range(rng.choice([1, 1, 1, 2])))
    levels = [axes[i:j] for i, j in zip([0, *cuts], [*cuts, len(axes)])]
    if rng.random() < 0.05:
        levels = rng.choice([[axes], [[0], [0]], [[0], [9]], [0, 1], [[0], [-1]], [[0], [64]], [[0.5], [1]]])
    flags = [op.flags for op in iterator.operands]
    dtypes = [iterator.requested_dtype(op) for op in iterator.operands]
    keywords = v.keywords(
        rng,
        op_flags=(1, repr(flags)),
        op_dtypes=(iterator.converts, v.maybe_odd(rng, repr(dtypes), 0.02)),
        order=(0.3, rng.choice(["'C'", "'F'", "'A'", "'K'"])),
        casting=(0.9 if iterator.converts else 0.4, "'unsafe'" if rng.random() < 0.8 else rng.choice(CASTING)),
        buffersize=(0.3, str(rng.choice([0, 1, 2, 3, 8]))),
    )
    names = "ijk"[: len(levels)]
    ops = ", ".join(iterator.names())
    text = f"{iterator.arrays()}{', '.join(names)}, = np.nested_iters([{ops}], {v.maybe_odd(rng, repr(levels), 0.02)}, {iterator.flags}{keywords})\n"
    known = [i for i, op in enumerate(iterator.operands) if op.text is not None]
    position = "multi_index" if "multi_index" in iterator.flags else "iterindex"
    inner = names[-1]
    where = ", ".join(f"{name}.{position}" for name in names)
    result = f"({where}, {', '.join(f'{inner}[{i}].copy()' for i in known)})"
    for name in reversed(names):
        result = f"[{result} for _ in {name}]"
    if rng.random() < 0.2:
        which = rng.choice(names)
        return f"{text}[{', '.join(step(rng, iterator, which) for _ in range(rng.randint(1, 4)))}]"
    return text + result


# Broadcasting ------------------------------------------------------------------


def broadcasting(rng):
    shape = v.shape(rng, None, 3)
    dtypes = v.NUMBERS if rng.random() < 0.7 else ["O", "T", "S3", "M8[s]", *v.STRUCTS]
    count = rng.choice([0, 1, 2, 2, 3, 5])
    arrays = [v.array(rng, rng.choice(dtypes), v.broadcastable(rng, shape)) for _ in range(count)]
    if rng.random() < 0.1:
        arrays.append(rng.choice([v.number(rng), v.odd(rng), v.array(rng, "i8", v.shape(rng))]))
    chosen = rng.random()
    if chosen < 0.35:
        attributes = ["shape", "nd", "ndim", "numiter", "size", "index", "iters", "nope"]
        steps = [
            rng.choice([
                f"attempt(getattr, b, {rng.choice(attributes)!r})", "attempt(next, b)", "b.reset()", "list(b)",
                "[i.coords for i in b.iters]", "attempt(setattr, b, 'index', 0)", "np.broadcast(b, 1).shape",
            ])  # fmt: skip
            for _ in range(rng.randint(1, 5))
        ]
        if rng.random() < 0.3:
            # At the end, because the iterators would move on from there.
            steps.append(rng.choice(["[list(i) for i in b.iters]", "[(next(i), i.index) for i in b.iters if b.size]"]))
        return f"b = np.broadcast({', '.join(arrays)})\n[{', '.join(steps)}]"
    if chosen < 0.65:
        a = v.array(rng, rng.choice(dtypes), v.broadcastable(rng, shape))
        if rng.random() < 0.2:
            a = f"{a}.view(Subclass)"
        target = repr(shape)
        if rng.random() < 0.15:
            target = rng.choice([v.odd(rng), str(v.shape(rng)), str(list(shape)), "(-1,)", "3", "np.int8(3)", "(1,) * 65"])
        keywords = v.keywords(rng, subok=(0.4, rng.choice(["True", "False"])))
        after = rng.choice(["b.base is a", "b.copy()", "b.flags", "b[...] + 1 if b.dtype.kind in 'iuf' else 0"])
        return f"a = {a}\nb = np.broadcast_to(a, {target}{keywords})\n{after}"
    if chosen < 0.88:
        keywords = v.keywords(rng, subok=(0.3, "True"))[2:]
        arguments = ", ".join([*arrays, *([keywords] if keywords else [])])
        after = rng.choice(["", "", "\nb[0][...] = 1", "\n[x.flags.writeable for x in b]", "\nb[-1].flags.writeable = True"])
        return f"b = np.broadcast_arrays({arguments}){after}"
    shapes = [str(v.broadcastable(rng, shape)) for _ in range(rng.choice([0, 1, 2, 3, 40]))]
    if rng.random() < 0.2:
        shapes.append(rng.choice(["3", "np.int8(1)", "[1, 2]", "-1", "(-2,)", "()", "1.5", "(1,) * 65", v.odd(rng)]))
    return f"np.broadcast_shapes({', '.join(shapes)})"


def strided(rng):
    """``as_strided`` within the bounds of the memory, and ``sliding_window_view``."""
    if rng.random() < 0.55:
        shape = v.shape(rng, rng.choice([1, 1, 2, 2, 3]), 5)
        axes = rng.sample(range(len(shape)), rng.randint(1, len(shape)))
        window = [rng.randint(0 if rng.random() < 0.1 else 1, max(shape[axis], 1)) for axis in axes]
        if rng.random() < 0.3:
            axes, window = None, [rng.randint(1, max(n, 1)) for n in shape]
        elif len(axes) == 1 and rng.random() < 0.5:
            [axes], [window] = axes, window
        if rng.random() < 0.1:
            window = rng.choice([-1, (1,), 100, (2, 2)])
        a = v.array(rng, rng.choice([*v.NUMBERS, "O", "S3", *v.STRUCTS]), shape)
        keywords = v.keywords(
            rng, axis=(0.9 if axes is not None else 0.1, v.maybe_odd(rng, repr(axes))), subok=(0.2, "True"), writeable=(0.3, "True")
        )
        return f"a = {a}\nnp.lib.stride_tricks.sliding_window_view(a, {v.maybe_odd(rng, repr(window))}{keywords})"
    dtype, size = rng.choice([("i1", 1), ("i2", 2), ("f4", 4), ("i8", 8), ("c16", 16), ("S3", 3), ("O", 8)])
    count = rng.choice([1, 4, 9, 20])
    start = rng.randrange(count)
    low = high = start
    shape, strides = [], []
    for _ in range(rng.choice([0, 1, 1, 2, 2, 3])):
        n, stride = rng.randint(0, 4), rng.choice([0, 1, 1, 2, 3, -1, -2])
        end = max(n - 1, 0) * stride
        if low + min(end, 0) >= 0 and high + max(end, 0) < count:
            low, high = low + min(end, 0), high + max(end, 0)
            shape.append(n)
            strides.append(stride * size)
    keywords = {"writeable": (0.3, rng.choice(["True", "False"])), "subok": (0.2, "True"), "check_bounds": (0.4, "True")}
    if rng.random() < 0.15:
        shape = [n + rng.choice([0, 0, 3]) for n in shape]
        keywords["check_bounds"] = (1, "True")
    text = f"a = np.arange({count}).astype({dtype!r})\n"
    arguments = f"{rng.choice([tuple, list])(shape)}, {tuple(strides)}{v.keywords(rng, **keywords)}"
    return f"{text}np.lib.stride_tricks.as_strided(a[{start}:], {arguments})"
