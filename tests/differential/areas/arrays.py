"""Arrays and scalars as objects, and functions that rearrange, join, split and convert them.

``GROUPS`` has one generator for each kind of code. Each can also run alone, for example
``fuzz arrays.joining``. The area consists of three files: this one, ``printing`` for the
text of arrays and numbers, and ``subclasses`` for classes that take part in what NumPy
does.

Checklist:

* ``shapes``: reshape, ravel, flatten, transpose, permute_dims, T, mT, matrix_transpose,
  swapaxes, moveaxis, rollaxis, squeeze, expand_dims, resize, atleast_1d, atleast_2d,
  atleast_3d, diagonal
* ``attributes``: getting, setting and deleting all attributes, flags and setflags
* ``conversions``: tobytes, tolist, item, tofile, fromfile, byteswap, dump, dumps, pickle,
  copy, deepcopy, getfield, setfield, view, astype, fill, conj, round
* ``protocols``: len, iter, in, bool, int, float, complex, index, format, hash, memoryview,
  __array_interface__, __array_struct__, ctypes, __sizeof__
* ``constructor``: np.ndarray with a buffer, an offset, strides and an order
* ``chains``: several operations one after the other, with views of views and assignments
* ``joining``: concatenate, stack, vstack, hstack, dstack, column_stack, block, append
* ``splitting``: split, array_split, hsplit, vsplit, dsplit, unstack
* ``repeating``: tile, repeat, roll, rot90, flip, fliplr, flipud
* ``broadcasting``: broadcast, broadcast_to, broadcast_arrays, broadcast_shapes,
  as_strided, sliding_window_view
* ``creation``: array, asarray, asanyarray, ascontiguousarray, asfortranarray,
  asarray_chkfinite, require, copy, copyto, astype, empty_like and the like, full,
  frombuffer, fromiter, fromfunction, fromstring
* ``scalars``: the same attributes and methods of scalars
* ``overlap``: shares_memory, may_share_memory, byte_bounds
* ``matrices``: matrix, asmatrix, bmat and their methods
* ``files``: memmap, fromfile, tofile
* ``references``: most of these with arrays of objects, and how many references are left
* ``changing``: most of these with arguments whose conversion changes the array
* ``standard``: __array_namespace__, __array_namespace_info__, __dlpack__, from_dlpack,
  device, to_device
* ``leftovers``: info, typename, mintypecode, ndim, shape, size, isscalar, iterable, isfortran,
  base_repr, Arrayterator, user_array.container and so on. There are no header files, so that
  get_include raises an exception.
"""

import math
import re

import values as v
from areas import printing, subclasses
from areas.subclasses import complete

DTYPES = v.NUMBERS * 3 + v.TIMES + v.STRINGS * 2 + v.STRUCTS * 2 + ["O"] * 4 + ["V4"]
CASTING = ["'no'", "'equiv'", "'safe'", "'same_kind'", "'unsafe'"]

# Long enough for loops that treat several elements at once, for buffers, and for the limit of 64
# dimensions.
LARGE_SHAPES = [(100,), (257,), (1000,), (20, 30), (3, 50), (50, 3), (8, 8, 8), (9000,)]
MANY_DIMENSIONS = [(1,) * 64, (1,) * 63, (1,) * 32 + (2,), (2,) + (1,) * 40, (0,) + (1,) * 63]


# Arguments ---------------------------------------------------------------------


def any_dtype(rng):
    return v.swapped(rng, rng.choice(DTYPES))


def subject(rng, shape=None, dtype=None, ordinary=False):
    """An array with any dtype, layout and class: its source code and its shape."""
    if shape is None:
        shape = v.shape(rng)
        chosen = rng.random()
        if chosen < 0.01:
            shape = rng.choice(MANY_DIMENSIONS)
            return f"np.zeros({shape}, {dtype or any_dtype(rng)!r})", shape
        if chosen < 0.04:
            shape = rng.choice(LARGE_SHAPES)
    text = v.array(rng, dtype or any_dtype(rng), shape)
    if not ordinary and rng.random() < 0.15:
        text = subclasses.dressed(rng, text)
    return text, shape


def without_objects(rng, text, shape):
    """The array, or another one if it has objects, whose memory consists of addresses."""
    if has_objects(text):
        return subject(rng, shape, rng.choice(v.NUMBERS))[0]
    return text


def has_objects(text):
    return bool(re.search(r"'O'|object", text))


def dtype_argument(rng, wrong=0.05):
    if rng.random() < wrong:
        return rng.choice(["'x'", "'i3'", "1", "()", "'S-1'", "{}", "('i4', -1)", "[('a',)]"])
    chosen = rng.random()
    if chosen < 0.1:
        return rng.choice(["int", "float", "complex", "bool", "object", "str", "bytes", "None", "np.void"])
    if chosen < 0.15:
        return rng.choice(["'S'", "'U'", "'V'", "'M8'", "'m8'", "'S0'", "'T'", "np.dtypes.StringDType()"])
    if chosen < 0.2:
        return rng.choice(["('i2', 2)", "('f8', (1, 2))", "('i4', 1)", "('i4', (0,))", "np.floating"])
    return repr(any_dtype(rng))


def axis(rng, ndim, wrong=0.05):
    """One axis, also in unusual forms."""
    if rng.random() < wrong:
        return rng.choice([v.odd(rng), str(ndim), str(-ndim - 1)])
    return v.integer(rng, rng.randrange(-ndim, ndim) if ndim else 0)


def axes(rng, ndim, several=0.4, none=0.2):
    """None, an axis, or several."""
    if rng.random() < none:
        return "None"
    if rng.random() >= several:
        return axis(rng, ndim)
    chosen = [axis(rng, ndim, 0.02) for _ in range(rng.randint(0, 3))]
    if ndim and rng.random() < 0.7:
        chosen = [str(a - rng.choice([0, 0, ndim])) for a in rng.sample(range(ndim), rng.randint(1, ndim))]
    text = f"({', '.join(chosen)}{',' if len(chosen) == 1 else ''})"
    return text if rng.random() < 0.8 else f"list({text})"


def shape_argument(rng, shape, wrong=0.08, unknown=0.25):
    """A shape as a tuple, or in another form that is accepted as well."""
    lengths = list(shape)
    if lengths and rng.random() < unknown:
        lengths[rng.randrange(len(lengths))] = -1
    if rng.random() < wrong:
        if rng.random() < 0.3:
            return v.odd(rng)
        place = rng.randint(0, len(lengths))
        lengths[place : place + rng.randint(0, 1)] = [rng.choice([-1, -2, 0, 2, 5, 1.0, "a", None, 2**40])]
    texts = [str(n) if type(n) is not int else v.integer(rng, n) for n in lengths]
    texts = [repr(n) if isinstance(n, str) and n == "a" else n for n in texts]
    listed = ", ".join(texts)
    chosen = rng.random()
    if chosen < 0.1:
        return f"[{listed}]"
    if chosen < 0.15:
        return f"np.array([{listed}], dtype=int)"
    if len(texts) == 1 and chosen < 0.6:
        return listed
    return f"({listed}{',' if len(texts) == 1 else ''})"


def separate(text):
    """The items of a tuple as arguments of their own, each with a comma after it."""
    text = text[1:-1].rstrip(",") if text.startswith("(") else text
    return f"{text}, " if text else ""


def value(rng, shape, dtypes=None):
    """Something to assign to an array: a number, a list or an array that can be broadcast."""
    if rng.random() < 0.3:
        return v.number(rng)
    dtype = rng.choice(dtypes or DTYPES)
    if rng.random() < 0.2:
        return v.element(rng, dtype)
    return v.array(rng, dtype, v.broadcastable(rng, shape), 0.3)


def arguments(rng, *texts):
    """Arguments, of which the last ones may be missing."""
    count = len(texts)
    while count and rng.random() < 0.4:
        count -= 1
    return ", ".join(texts[:count])


# Groups ------------------------------------------------------------------------


@complete
def shapes(rng):
    a, shape = subject(rng)
    n = len(shape)
    size = math.prod(shape)
    order_copy = v.keywords(
        rng, order=(0.4, v.order(rng)), copy=(0.2, rng.choice(["True", "False", "None", v.odd(rng)]))
    )
    new = shape_argument(rng, v.factors(rng, size) if size else v.shape(rng) + (0,))
    wide = shape_argument(rng, v.shape(rng), unknown=0.02)
    permutation = rng.sample(range(n), n)
    permutation = [str(i - rng.choice([0, 0, 0, n])) for i in permutation]
    if rng.random() < 0.1:
        permutation = [axis(rng, n) for _ in range(rng.randint(0, n + 1))]
    permutation = ", ".join(permutation)
    one = axis(rng, n)
    other = axis(rng, n)
    call = rng.choice(
        [
            f"a.reshape({new}{order_copy})",
            f"a.reshape({separate(new)}{order_copy[2:]})",
            f"np.reshape(a, {new}{order_copy})",
            f"a.ravel({arguments(rng, v.order(rng))})",
            f"np.ravel(a, {v.order(rng)})",
            f"a.flatten({arguments(rng, v.order(rng))})",
            f"a.transpose({permutation})",
            f"a.transpose([{permutation}])",
            f"np.transpose(a, [{permutation}])",
            f"np.permute_dims(a{rng.choice(['', ', None', f', [{permutation}]'])})",
            "a.T",
            "a.mT",
            "np.matrix_transpose(a)",
            f"a.swapaxes({one}, {other})",
            f"np.swapaxes(a, {one}, {other})",
            f"np.moveaxis(a, {axes(rng, n)}, {axes(rng, n)})",
            f"np.moveaxis(a, {one}, {other})",
            f"np.rollaxis(a, {arguments(rng, one, axis(rng, n + 1))})",
            f"a.squeeze({arguments(rng, axes(rng, n))})",
            f"np.squeeze(a, {axes(rng, n)})",
            f"np.expand_dims(a, {axes(rng, n + 1)})",
            f"np.resize(a, {wide})",
            f"a.resize({wide}{rng.choice(['', ', refcheck=False', ', refcheck=True'])})",
            f"a.resize({separate(wide)}{rng.choice(['', 'refcheck=False'])})",
            f"np.atleast_{rng.randint(1, 3)}d(a)",
            f"np.atleast_{rng.randint(1, 3)}d({subject(rng)[0]}, {v.number(rng)}, a)",
            f"a.diagonal({arguments(rng, axis(rng, 3), one, other)})",
            f"np.diagonal(a, {axis(rng, 2)}, {one}, {other})",
        ]
    )
    return f"a = {a}\nr = {call}\nr, getattr(r, 'strides', None)"


# Operations that arrays of many shapes accept.
VIEWS = """
    {}.T|{}.mT|{}[::-1]|{}[..., ::-1]|{}[::2]|{}[1:]|{}[..., 1:]|{}[:1]|{}[..., :0]|{}[None]|{}[..., None]
    {}[0]|{}[..., 0]|{}[-1:]|{}[...]|{}[:, None]|{}[()]|{}.swapaxes(0, -1)|np.moveaxis({}, 0, -1)
    np.rollaxis({}, -1)|{}.squeeze()|{}.squeeze(0)|np.expand_dims({}, 1)|np.expand_dims({}, (0, -1))
    np.broadcast_to({}, (2, *{}.shape))|np.broadcast_to({}, {}.shape)|{}.diagonal()|np.diagonal({}, -1)
    {}.reshape(-1)|{}.reshape({}.shape[::-1])|{}.reshape({}.shape, order='F')|{}.reshape(1, -1)
    {}.reshape(-1, 2)|{}.reshape(2, -1, order='F')|{}.reshape(-1, order='A')|{}.reshape(-1, copy=False)
    {}.view()|{}.view({}.dtype)|{}.view('u1')|{}.view('V2')|{}.view('i2')|{}.view(np.matrix)
    {}.view(np.recarray)|{}.view('i4, i4')|{}.view(Info)|{}.view(np.ndarray)|{}.real|{}.imag
    np.lib.stride_tricks.sliding_window_view({}, 2, axis=0)|np.flip({})|np.rot90({})|np.fliplr({})
    np.rot90({}, 1, (0, -1))|np.atleast_2d({})|np.atleast_3d({})|np.split({}, [1])[1]
    np.array_split({}, 2, axis=-1)[1]|np.unstack({})[0]|np.array({}, copy=None, ndmin=3)
    np.asarray(memoryview({}))|{}.astype({}.dtype, copy=False)|np.ascontiguousarray({})
    np.asfortranarray({})|np.require({}, None, 'F')|np.asarray({}, order='F')
"""
COPIES = """
    {}.copy()|{}.copy('F')|{}.copy('K')|{}.copy('A')|{}.ravel()|{}.ravel('K')|{}.ravel('A')|{}.ravel('F')
    {}.flatten()|{}.flatten('F')|{}.flatten('K')|np.array({}, order='K')|np.array({}, order='A')
    {}.astype('f4', order='K')|{}.astype('c16', order='A')|{}.astype('O')|np.zeros_like({})
    np.ones_like({}, order='A')|np.full_like({}, 1, order='F')|{}.byteswap()
    {}.byteswap().view({}.dtype.newbyteorder())|np.concatenate([{}, {}])|np.concatenate([{}, {}], axis=-1)
    np.concatenate([{}, {}], axis=None)|np.stack([{}, {}], -1)|np.hstack([{}, {}])|np.tile({}, 2)
    np.repeat({}, 2, axis=-1)|np.roll({}, 1, axis=0)|np.roll({}, 1)|np.block([[{}], [{}]])
    {}[{} == {}]|{}[[0, -1]]|{}[:, [0]]|{}.take([0, 0], axis=-1)|{}.sum(0)|{} + {}|{} * 2|np.negative({})
    np.where({}, {}, 0)|pickle.loads(pickle.dumps({}))|copy.deepcopy({})
    np.frombuffer({}.tobytes('A'), {}.dtype)|np.lib.stride_tricks.as_strided({})
"""
CHANGES = """
    {}.shape = {}.shape[::-1]|{}.shape = -1|{}.shape = (1, *{}.shape)|{}.shape += (1,)|{}.dtype = 'u1'
    {}.dtype = {}.dtype.newbyteorder()|{}.strides = {}.strides|{}.strides = {}.strides[::-1]
    {}[...] = 1|{}[::-1] = {}|{}[1:] = {}[:-1]|{}[..., 1:] = {}[..., :-1]|{} += {}|{}[...] = {}.T
    {}.flat = range(3)|{}.sort()|{}.fill(3)|{}.flags.writeable = False|{}.setflags(align=False)
    {}.byteswap(True)|{}.real = 0|np.copyto({}, {}[::-1])|{}.put([0], 5)|np.putmask({}, {}, 1)
    {}.partition(0)|{}[0] = {}[-1]|{} *= 2
"""
VIEWS, COPIES, CHANGES = (
    [step for line in text.strip().split("\n") for step in line.strip().split("|")] for text in (VIEWS, COPIES, CHANGES)
)


@complete
def chains(rng):
    a, _ = subject(rng)
    names = "abcde"
    lines = [f"a = {a}"]
    for i in range(1, rng.randint(2, 5)):
        # Usually of the last array.
        source = names[rng.choice([i - 1, i - 1, i - 1, rng.randrange(i)])]
        step = rng.choice(VIEWS if rng.random() < 0.65 else COPIES)
        lines.append(f"{names[i]} = {step.replace('{}', source)}")
        if rng.random() < 0.15:
            lines.append(rng.choice(CHANGES).replace("{}", names[rng.randint(0, i)]))
    last = names[i]
    seen = [
        f"{last}.strides",
        f"{last}.strides, np.shares_memory(a, {last})",
        f"{last}.base is a, {last}.strides",
        f"{last}.tobytes()",
        f"{last}.tolist()",
        f"repr({last})",
        rng.choice(CHANGES).replace("{}", last),
    ]
    text = "\n".join([*lines, rng.choice(seen)])
    if re.search(r"None|atleast_3d|expand_dims|stack|sliding|_to\(|3\)", text):
        # NumPy writes to memory behind matrices when it stacks or transposes them with three
        # dimensions.
        text = text.replace("np.matrix", "Info")
    return without_references(rng, text) if re.search(r"tobytes|memoryview|\.view\('", text) else text


def without_references(rng, text):
    """Code whose arrays have numbers in the place of objects, because the bytes of references are
    addresses."""
    return re.sub(r"'O'|object", lambda _: repr(rng.choice(v.NUMBERS)), text)


FLAG_NAMES = """
    C_CONTIGUOUS F_CONTIGUOUS OWNDATA WRITEABLE ALIGNED WRITEBACKIFCOPY C F O W A X B CA FA CONTIGUOUS
    FORTRAN BEHAVED CARRAY FARRAY FNC FORC
""".split()
FLAG_ATTRIBUTES = """
    c_contiguous f_contiguous owndata writeable aligned writebackifcopy contiguous fortran behaved
    carray farray fnc forc num
""".split()
# The flags that can be changed.
CHANGEABLE = "WRITEABLE W ALIGNED A WRITEBACKIFCOPY X".split()


@complete
def attributes(rng):
    a, shape = subject(rng)
    n = len(shape)
    size = math.prod(shape)
    truth = v.maybe_odd(rng, rng.choice(["True", "False", "0", "1", "np.True_", "np.False_"]), 0.1)
    name = rng.choice(
        "shape strides dtype flat real imag data flags T mT base size nbytes itemsize ndim ctypes device"
        " __array_interface__ __array_struct__ __array_priority__ foo".split()
    )
    strides = [rng.choice([0, 1, 2, 4, 8, -4, -8, 16]) for _ in range(n + (rng.random() < 0.05))]
    strides = shape_argument(rng, strides, unknown=0)
    if has_objects(a):
        # NumPy would take any bytes for references.
        strides = f"[{rng.choice([-1, 0, 1, 2])} * n for n in a.strides]"
    statement = rng.choice(
        [
            f"a.shape = {shape_argument(rng, v.factors(rng, size) if size else (0,))}",
            f"a._set_shape({shape_argument(rng, v.factors(rng, size) if size else (0,))})",
            f"a.strides = {strides}",
            f"a.dtype = {dtype_argument(rng)}",
            f"a._set_dtype({dtype_argument(rng)})",
            f"a.flat = {value(rng, (rng.randint(0, 5),))}",
            f"a.flat = {value(rng, shape)}",
            f"a.real = {value(rng, shape)}",
            f"a.imag = {value(rng, shape)}",
            f"a.flags.{rng.choice(['writeable', 'aligned', 'writebackifcopy'])} = {truth}",
            f"a.flags[{rng.choice(CHANGEABLE)!r}] = {truth}",
            f"a.setflags({arguments(rng, truth, 'None', 'False')})",
            f"a.setflags({v.keywords(rng, write=(0.5, truth), align=(0.4, truth), uic=(0.2, truth))[2:]})",
        ]
    )
    if rng.random() < 0.1:
        statement = rng.choice(
            [
                f"a.{name} = {v.odd(rng)}",
                f"del a.{name}",
                f"a.flags.{rng.choice(FLAG_ATTRIBUTES)} = {truth}",
                f"a.flags[{rng.choice([*FLAG_NAMES, 'num', 'x'])!r}] = {truth}",
            ]
        )
    dtypes = rng.choice([v.COMPLEX, v.COMPLEX, ["O"], v.TIMES, v.NUMBERS])
    if ".imag" in statement or ".real" in statement:
        a = subject(rng, shape, v.swapped(rng, rng.choice(dtypes)))[0]
    seen = rng.choice(
        [
            f"r = a.{name}",
            f"r = [getattr(a.flags, n) for n in {FLAG_ATTRIBUTES}]",
            f"r = a.flags[{v.maybe_odd(rng, repr(rng.choice(FLAG_NAMES)), 0.1)}]",
            "r = str(a.flags), a.flags == a.copy().flags, a.flags != 1",
            f"r = a.real, a.imag",
            "r = a.ndim, a.shape, a.strides, a.size, a.nbytes, a.itemsize, a.dtype, a.device",
        ]
    )
    text = f"a = {a}\n"
    if re.search(r"uic=|writebackifcopy|WRITEBACKIFCOPY|'X'|setflags\([^,=]*,[^,]*,", statement):
        # NumPy takes away the base of views, which are in danger then.
        text += "a = np.array(a)\n"
    elif rng.random() < 0.2:
        # A view of something else, whose memory may be larger.
        text += f"b = a\na = {rng.choice(['a[...]', 'a.view()', 'a.T', 'a.reshape(-1)', 'a[:1]', 'a.view(np.ndarray)'])}\n"
    text += statement if rng.random() < 0.75 else seen
    if "__array_struct__" in text and " = a." in text or "ctypes" in seen and seen in text:
        text += "\nr = type(r).__name__"
    if "__array_interface__" in seen and seen in text:
        text += "\ndel r['data']"
    return text


def file(rng):
    """Bytes of a file, as source code."""
    return repr(bytes(rng.choice([0, 1, 2, 48, 49, 32, 255]) for _ in range(rng.choice([0, 1, 7, 8, 16, 24]))))


SEPARATORS = ["''", "' '", "','", "', '", "'\\n'", "' , '", "'x'", "'%'", "b','", "None", "'  '"]
FORMATS = ["'%s'", "''", "'%d'", "'%.3f'", "'%r'", "'%s%s'", "'x'", "'%5s'", "'{}'", "None", "'%x'"]


@complete
def conversions(rng):
    a, shape = subject(rng)
    n = len(shape)
    protocol = rng.randint(-1, 6)
    dtype = dtype_argument(rng)
    index = ", ".join(v.integer(rng, rng.randint(-k, k - 1)) if k else "0" for k in shape)
    if rng.random() < 0.3:
        index = v.maybe_odd(rng, str(rng.randint(-math.prod(shape) - 1, math.prod(shape))), 0.2)
    text = f"a = {a}\n"
    call = rng.choice(
        [
            f"a.tobytes({arguments(rng, v.order(rng))})",
            f"a.tobytes(order={v.order(rng)})",
            "a.tolist()",
            f"a.item({index})",
            f"a.item({rng.choice(['', '()', f'[{index}]', f'({index})'])})",
            f"a.byteswap({arguments(rng, rng.choice(['True', 'False', v.odd(rng)]))})",
            f"a.byteswap(inplace={rng.choice(['True', 'False'])})",
            f"pickle.loads(pickle.dumps(a, protocol={protocol}))",
            "pickle.loads(pickle.dumps(a, 5, buffer_callback=buffers.append), buffers=buffers), len(buffers)",
            "pickle.loads(a.dumps())",
            f"a.__reduce_ex__({v.maybe_odd(rng, str(protocol), 0.1)})[:2]",
            f"a.__reduce__(), [type(x).__name__ for x in a.__reduce_ex__(5)[1]]",
            "copy.copy(a)",
            "copy.deepcopy(a)",
            f"a.__copy__({arguments(rng, v.order(rng))})",
            f"a.__deepcopy__({{}})",
            "bytes(pickle.PickleBuffer(a).raw())",
            f"a.copy({arguments(rng, v.order(rng))})",
            f"a.copy(order={v.order(rng)})",
            f"np.copy(a{v.keywords(rng, order=(0.5, v.order(rng)), subok=(0.4, 'True'))})",
            f"a.view({arguments(rng, dtype, 'np.ndarray')})",
            f"a.view({rng.choice(['np.ndarray', 'np.matrix', 'np.recarray', 'np.memmap', 'type=np.matrix', 'int', v.odd(rng)])})",
            f"a.view({v.keywords(rng, dtype=(0.7, dtype), type=(0.5, rng.choice(['np.matrix', 'np.recarray', v.odd(rng)])))[2:]})",
            f"a.astype({dtype}{conversion_options(rng)})",
            f"a.getfield({dtype}, {v.integer(rng, rng.randint(-1, 8))})",
            f"a.setfield({value(rng, shape)}, {dtype}, {v.integer(rng, rng.randint(-1, 8))})",
            f"a.fill({v.element(rng, rng.choice(DTYPES))})",
            f"a.fill({value(rng, shape)})",
            f"a.conj()",
            f"a.conjugate({arguments(rng, 'a')})",
            f"a.round({arguments(rng, str(rng.randint(-3, 5)))})",
            "a.__array__(" + arguments(rng, dtype) + v.keywords(rng, copy=(0.3, rng.choice(["True", "False", "None"]))) + ")",
        ]
    ).replace("(, ", "(")
    if "tobytes" in call or "protocol" in call or re.search("pickle|Pickle", call):
        text = f"a = {without_objects(rng, a, shape)}\n"
    if "buffers" in call:
        text += "buffers = []\n"
    return f"{text}r = {call}\nr"


def conversion_options(rng):
    """The arguments of `astype` after the first."""
    return v.keywords(
        rng,
        order=(0.25, v.order(rng)),
        casting=(0.3, v.maybe_odd(rng, rng.choice(CASTING))),
        subok=(0.2, rng.choice(["True", "False"])),
        copy=(0.3, rng.choice(["True", "False", "None", "np._CopyMode.IF_NEEDED"])),
    )


FORMAT_SPECS = ["", "", "s", "5", ">10", "<8s", ".2f", "d", "x", "e", "g", "08.3f", "+", "%", "n", "10.3", "%Y"]


@complete
def protocols(rng):
    if rng.random() < 0.5:
        shape = rng.choice([(), (), (1,), (1, 1), (0,), (2,), (1, 1, 1)])
        a, shape = subject(rng, shape)
    else:
        a, shape = subject(rng)
    call = rng.choice(
        [
            "len(a)",
            "[x for x in a]",
            "list(iter(a))",
            f"{value(rng, shape)} in a",
            f"{v.odd(rng)} in a",
            "bool(a)",
            "not a",
            "int(a)",
            "float(a)",
            "complex(a)",
            "a.__complex__()",
            "operator.index(a)",
            "list(range(9))[a]",
            "hash(a)",
            f"format(a, {rng.choice(FORMAT_SPECS)!r})",
            f"a.__format__({v.maybe_odd(rng, repr(rng.choice(FORMAT_SPECS)), 0.2)})",
            "memoryview(a)",
            f"memoryview(a).cast('B').{rng.choice(['shape', 'format', 'tobytes()'])}",
            "a.data",
            f"np.asarray(memoryview(a))",
            "bytes(memoryview(a))",
            "np.size(a) == 1 or bytes(a)",
            f"a.__buffer__({rng.choice([0, 1, 4, 8, 24, 56, 88, 152, 284, 285, 1024])})",
            "{k: x for k, x in a.__array_interface__.items() if k != 'data'}",
            "a.__array_interface__['data'][1]",
            "a.__sizeof__() - a.nbytes * a.flags.owndata",
            "a.__array_priority__, type(a.__array_struct__).__name__",
            "a.ctypes.shape[:], a.ctypes.strides[:], type(a.ctypes.data_as(ctypes.c_void_p)).__name__",
            f"a.ctypes.{rng.choice(['shape', 'strides'])}_as(ctypes.{rng.choice(['c_long', 'c_int', 'c_short', 'c_char'])})[:]",
            "a.ctypes.data - a.__array_interface__['data'][0], a.ctypes._as_parameter_.value == a.ctypes.data",
            "ctypes.cast(a.ctypes, ctypes.c_void_p).value == a.ctypes.data",
            f"np.ndarray[{rng.choice(['int', 'int, float', '()', 'int, int, int', '(int, str)'])}]",
            f"dir(a) == dir(type(a)) or sorted(set(dir(a)) - set(dir(type(a))))",
            "divmod(int(a.size), 2), a.__len__()",
            "a == a, a != a",
            "round(a)",
            "abs(a)",
            "math.trunc(a)",
            "math.floor(a)",
            "reversed(a), list(reversed(a))",
            "sum(a)",
            "max(a)",
            "f'{a} {a!r}'",
        ]
    )
    if re.search(r"memoryview|bytes|a\.data$|__buffer__", call):
        a = without_objects(rng, a, shape)
    return f"a = {a}\n{call}"


@complete
def constructor(rng):
    dtype = dtype_argument(rng)
    shape = v.shape(rng, rng.choice([0, 1, 1, 2, 2, 3]), 3)
    itemsize = rng.choice([1, 2, 4, 8, 8, 16])
    strides, step = [], itemsize
    for n in reversed(shape):
        strides.insert(0, step * rng.choice([1, 1, 1, 1, 2, -1, 0]))
        step *= n
    buffer = rng.choice(
        [
            f"bytes({rng.choice([0, 8, 24, 64, 200])})",
            f"bytearray(range({rng.choice([8, 24, 64, 200])}))",
            f"np.arange({rng.choice([0, 3, 9, 30])})",
            f"memoryview(np.arange(6.0).reshape(2, 3))",
            "array.array('d', [1, 2, 3])",
            "np.arange(12).reshape(3, 4)[:, ::2]",
            "readonly(np.arange(20))",
            rng.choice([x for x in v.ODD if x != "None"]),
        ]
    )
    if rng.random() < 0.25:
        # Without a buffer, only the memory of objects is initialised.
        dtype = rng.choice(["object", "'O'", "[('a', 'O'), ('b', 'O', 2)]", "'T'"])
        options = v.keywords(
            rng, order=(0.5, v.order(rng)), offset=(0.1, "8"), strides=(0.1, "8"), buffer=(0.1, "None")
        )
    else:
        options = f", buffer={buffer}"
        options += v.keywords(
            rng,
            offset=(0.4, v.maybe_odd(rng, v.integer(rng, rng.choice([0, 1, 4, 8, 16, -8])), 0.1)),
            strides=(0.4, shape_argument(rng, strides, unknown=0)),
            order=(0.3, v.order(rng)),
        )
    cls = rng.choice(["np.ndarray"] * 6 + ["np.recarray", "Info", "Logged", "Plain"])
    if cls == "np.recarray":
        options = options.replace("buffer=", "buf=")
    return f"{cls}({shape_argument(rng, shape, unknown=0.02)}, {dtype}{options})"


def pieces(rng, equal=False, odd=0.06):
    """Arrays that fit together along one axis: their texts, the axis and the dimensions. Or
    `equal` ones, whose shapes are the same."""
    shape = list(v.shape(rng, rng.choice([0, 1, 1, 2, 2, 3] if equal else [0, *[1, 1, 2, 2, 3] * 3])))
    joined = rng.randrange(len(shape)) if shape else 0
    count = rng.choice([1, 2, 2, 2, 3, 4]) if rng.random() < 0.96 else 0
    dtypes = rng.choice([v.NUMBERS, v.NUMBERS, v.STRINGS, v.TIMES, v.STRUCTS, DTYPES])
    if rng.random() < 0.4:
        dtypes = [rng.choice(dtypes)]
    texts = []
    for _ in range(count):
        if shape and not equal and rng.random() < 0.6:
            shape[joined] = rng.randint(0, 4)
        if rng.random() < odd:
            texts.append(rng.choice([v.number(rng), v.odd(rng), subject(rng)[0], "[]", "[1, 2]", "[[1], [2]]"]))
        else:
            texts.append(subject(rng, tuple(shape), v.swapped(rng, rng.choice(dtypes)))[0])
    return texts, joined, len(shape)


@complete
def joining(rng):
    if rng.random() < 0.15:
        return blocks(rng)
    function = rng.choice(["concatenate"] * 3 + ["concat", "append", "stack", "vstack", "hstack", "dstack", "column_stack", "r_", "c_", "block"])
    chooses_axis = function in ("concatenate", "concat", "append")
    texts, joined, n = pieces(rng, equal=rng.random() < (0.3 if chooses_axis else 0.9))
    if texts and rng.random() < 0.4:
        texts = [texts[0]] + [rng.choice([texts[0], f"({texts[0]}).copy()"]) for _ in texts[1:]]
    arrays = ", ".join(texts) + ("," if len(texts) == 1 else "")
    arrays = f"({arrays})" if function != "block" and rng.random() < 0.25 else f"[{arrays}]"
    if rng.random() < 0.05:
        arrays = rng.choice([subject(rng)[0], v.odd(rng), f"iter({arrays})", f"np.array({arrays})"])
    position = str(joined - rng.choice([0, 0, 0, n])) if rng.random() < 0.7 else axis(rng, n + 1)
    out = ""
    common = v.keywords(
        rng,
        dtype=(0.25, dtype_argument(rng)),
        casting=(0.25, v.maybe_odd(rng, rng.choice(CASTING))),
    )
    options = v.keywords(rng, axis=(0.7, rng.choice([position, position, position, "None"]))) + common
    if rng.random() < 0.15:
        out = f"out = {subject(rng, dtype=rng.choice(v.NUMBERS))[0]}\n"
        if rng.random() < 0.7:
            # One that fits.
            out = f"out = np.zeros_like(np.concatenate({arrays}{options}), dtype={v.dtype(rng)})\n"
        options += ", out=out"
    if function in ("concatenate", "concat", "stack"):
        call = f"np.{function}({arrays}{options if rng.random() < 0.8 else f', {position}'})"
    elif function in ("vstack", "hstack"):
        call = f"np.{function}({arrays}{common})"
    elif function == "append":
        call = f"np.append({', '.join([arrays, arrays, position][: rng.choice([2, 3])])})"
    elif function in ("r_", "c_"):
        call = f"np.{function}[{', '.join(texts) or '1:3'}]"
    else:
        call = f"np.{function}({arrays})"
    if out and "out=out" not in call:
        out = ""
    if re.match(r"np\.d?stack", call):
        # The result has too few axes for what NumPy does with it.
        call = call.replace("np.matrix", "Plain")
    return out + call


def blocks(rng):
    """`np.block` with nested lists."""
    height, width = rng.randint(1, 3), rng.randint(1, 3)
    rows = [rng.randint(0, 3) for _ in range(height)]
    columns = [rng.randint(0, 3) for _ in range(width)]
    dtypes = rng.choice([v.NUMBERS, v.STRINGS, DTYPES])
    lists = []
    for m in rows:
        row = []
        for k in columns:
            shape = (m, k) if rng.random() < 0.95 else v.shape(rng, 2)
            row.append(subject(rng, shape, rng.choice(dtypes))[0])
        lists.append(f"[{', '.join(row)}]" if rng.random() < 0.97 else row[0])
    text = f"[{', '.join(lists)}]"
    if rng.random() < 0.2:
        text = f"[{text}, {text}]"
    return f"np.block({text})"


@complete
def splitting(rng):
    a, shape = subject(rng)
    n = len(shape)
    along = rng.randrange(n) if n else 0
    length = shape[along] if n else 0
    sections = rng.choice(
        [
            str(rng.choice([k for k in range(1, length + 1) if length % k == 0] or [1])),
            v.integer(rng, rng.randint(-1, 5)),
            str([rng.randint(-2, length + 2) for _ in range(rng.randint(0, 4))]),
            f"np.array({sorted(rng.randint(0, length) for _ in range(rng.randint(0, 3)))}, dtype=int)",
            str(tuple(sorted(rng.randint(0, length) for _ in range(rng.randint(0, 3))))),
            v.odd(rng),
        ]
    )
    position = str(along - rng.choice([0, 0, n])) if rng.random() < 0.8 else axis(rng, n)
    call = rng.choice(
        [
            f"np.split(a, {arguments(rng, sections, position) or sections})",
            f"np.split(a, {sections}, axis={position})",
            f"np.array_split(a, {arguments(rng, sections, position) or sections})",
            f"np.array_split(a, {sections}, {position})",
            f"np.hsplit(a, {sections})",
            f"np.vsplit(a, {sections})",
            f"np.dsplit(a, {sections})",
            f"np.unstack(a{rng.choice(['', f', axis={position}'])})",
        ]
    )
    return f"a = {a}\n{call}"


@complete
def repeating(rng):
    a, shape = subject(rng)
    n = len(shape)
    along = rng.randrange(n) if n else 0
    length = shape[along] if n else 1
    position = str(along - rng.choice([0, 0, n])) if rng.random() < 0.8 else axis(rng, n)
    counts = str([rng.randint(0, 3) for _ in range(length if rng.random() < 0.9 else length + 1)])
    repeats = rng.choice([v.integer(rng, rng.randint(-1, 3)), counts, f"np.array({counts}, 'u1')", v.odd(rng)])
    shift = rng.choice([v.integer(rng, rng.randint(-9, 9)), str(rng.randint(-9, 9)), "(1, 2)", "[1, -1]", v.odd(rng)])
    call = rng.choice(
        [
            f"np.tile(a, {rng.choice([shape_argument(rng, v.shape(rng, None, 3), unknown=0), v.integer(rng, rng.randint(0, 3))])})",
            f"np.repeat(a, {repeats}, axis={position})",
            f"np.repeat(a, {repeats})",
            f"a.repeat({arguments(rng, repeats, position)})",
            f"np.roll(a, {shift})",
            f"np.roll(a, {shift}, {axes(rng, n)})",
            f"np.roll(a, {shift}, axis={position})",
            f"np.rot90(a, {arguments(rng, v.integer(rng, rng.randint(-5, 5)), axes(rng, n, 0.9))})".replace(", )", ")"),
            f"np.flip(a, {axes(rng, n)})",
            "np.flip(a)",
            "np.fliplr(a)",
            "np.flipud(a)",
        ]
    )
    return f"a = {a}\n{call}"


@complete
def broadcasting(rng):
    whole = v.shape(rng, rng.choice([1, 2, 2, 3]))
    count = rng.choice([0, 1, 2, 2, 3, 3, 4])
    arrays = [subject(rng, v.broadcastable(rng, whole))[0] for _ in range(count)]
    if rng.random() < 0.1:
        arrays.append(rng.choice([v.odd(rng), subject(rng)[0], v.number(rng)]))
    a, shape = subject(rng, v.broadcastable(rng, whole))
    shapes = [shape_argument(rng, v.broadcastable(rng, whole), 0.05, 0.02) for _ in range(count)]
    window = [rng.randint(1, max(n, 1)) if rng.random() < 0.95 else n + 1 for n in shape]
    chosen = rng.random()
    if chosen < 0.3:
        text = f"b = np.broadcast({', '.join(arrays)})\n"
        return text + rng.choice(
            [
                "(b.shape, b.size, b.nd, b.ndim, b.index, b.numiter)",
                "list(b), b.index, next(b)",
                "next(b), b.index, [i.index for i in b.iters], b.reset(), b.index",
                "[type(i).__name__ for i in b.iters], [i.base for i in b.iters]",
                "len(b)",
                "b.shape = 3",
                "np.broadcast(b, np.zeros(3)).shape",
            ]
        )
    if chosen < 0.5:
        target = shape_argument(rng, whole, unknown=0.02)
        text = f"a = {a}\nr = np.broadcast_to(a, {target}{v.keywords(rng, subok=(0.4, 'True'))})\n"
        return text + rng.choice(["r", "r, r.strides", "r[...] = 1", "r.flags.writeable = True", "r.setflags(write=True)"])
    if chosen < 0.7:
        text = f"r = np.broadcast_arrays({', '.join(arrays)}{v.keywords(rng, subok=(0.4, 'True'))})\n".replace("(, ", "(")
        return text + rng.choice(
            ["r", "r, [x.strides for x in r]", "r[0][...] = 1\nr", "r[0].flags.writeable = True\nr[0][...] = 0",
             "r[-1].flags.writeable, memoryview(r[-1]).readonly", "[x.__array_interface__['data'][1] for x in r]"]
        )  # fmt: skip
    if chosen < 0.8:
        return f"np.broadcast_shapes({', '.join(shapes)})"
    if chosen < 0.9:
        strides = tuple(rng.choice([0, 1, 4, 8]) for _ in shape)
        options = v.keywords(
            rng,
            shape=(0.6, str(tuple(rng.randint(0, 2) for _ in shape))),
            strides=(0.4, str(strides)),
            subok=(0.3, "True"),
            writeable=(0.4, "False"),
        )
        # Views that stay inside of the memory.
        a = f"np.zeros(64, {v.dtype(rng, swapped=0)})[:{rng.randint(1, 9)}].reshape(-1)"
        return f"a = {a}\nnp.lib.stride_tricks.as_strided(a{options.replace(str(strides), '(8,)')})[:0]"
    options = v.keywords(
        rng, axis=(0.4, axes(rng, len(shape))), subok=(0.3, "True"), writeable=(0.3, "True")
    )
    window = shape_argument(rng, tuple(window), unknown=0)
    return f"a = {a}\nr = np.lib.stride_tricks.sliding_window_view(a, {window}{options})\nr, r.strides"


def convertible(rng):
    """Something that can be converted to an array."""
    chosen = rng.random()
    if chosen < 0.5:
        return subject(rng)[0]
    if chosen < 0.7:
        dtype = rng.choice(["i8", "f8", "?", "c16", "O", "U2", "S3", "M8[D]"])
        shape = v.shape(rng, rng.choice([0, 1, 1, 2, 2, 3]), 3)
        text = v.nested(rng, shape, lambda: v.element(rng, dtype if rng.random() < 0.9 else rng.choice(v.NUMBERS)))
        if rng.random() < 0.1:
            text = text.replace("], [", "], [1, ", 1)
        return text if rng.random() < 0.8 else f"tuple({text})"
    if chosen < 0.85:
        return rng.choice(
            [
                "range(5)",
                "b'abc'",
                "bytearray(b'abc')",
                "memoryview(b'abcd')",
                "memoryview(np.arange(6).reshape(2, 3))",
                "(ctypes.c_int * 3)(1, 2, 3)",
                "ctypes.c_double(2.5)",
                "array.array('h', [1, 2])",
                "[np.arange(3), np.arange(3)]",
                "[np.arange(3), [1, 2, 3.5]]",
                "[np.array(1), 2, np.int8(3)]",
                "{1: 2}",
                "'text'",
                "['a', 'bcd', b'e']",
                "[1, 'a', 2.5]",
                "[None, 1]",
                "[[1, 2], [3]]",
                "[[], []]",
                "[[], [1]]",
                "fractions.Fraction(1, 2)",
                "decimal.Decimal('1.5')",
                "datetime.date(2020, 1, 2)",
                "[datetime.datetime(2020, 1, 2, 3), datetime.timedelta(1)]",
                "(x for x in [1, 2])",
                v.odd(rng),
                v.number(rng),
            ]
        )
    return subclasses.duck(rng)


@complete
def creation(rng):
    a = convertible(rng)
    dtype = dtype_argument(rng)
    like = subject(rng)[0]
    copy = rng.choice(["True", "False", "None", "np._CopyMode.ALWAYS", v.odd(rng)])
    options = v.keywords(
        rng,
        dtype=(0.3, dtype),
        order=(0.25, v.order(rng)),
        copy=(0.25, copy),
        device=(0.05, rng.choice(["'cpu'", "None", "'gpu'"])),
        like=(0.05, rng.choice([like, "Duck()", "1"])),
    )
    more = options.replace(", device=", ", ndmin=") if rng.random() < 0.5 else options
    more = v.keywords(
        rng,
        dtype=(0.3, dtype),
        copy=(0.25, copy),
        order=(0.25, v.order(rng)),
        subok=(0.3, rng.choice(["True", "False"])),
        ndmin=(0.3, v.maybe_odd(rng, str(rng.randint(0, 4)), 0.1)),
        ndmax=(0.1, v.maybe_odd(rng, str(rng.randint(0, 3)), 0.1)),
        like=(0.05, rng.choice([like, "Duck()", "1"])),
    )
    alike = v.keywords(
        rng,
        dtype=(0.4, dtype),
        order=(0.4, v.order(rng)),
        subok=(0.3, rng.choice(["True", "False"])),
        shape=(0.3, shape_argument(rng, v.shape(rng), unknown=0.02)),
        device=(0.05, rng.choice(["'cpu'", "None", "'gpu'"])),
    )
    requirements = rng.choice(
        ["None", "'C'", "'F'", "['A', 'W']", "['O']", "['C', 'F']", "'E'", "['ENSUREARRAY', 'OWNDATA']", "'X'", "[]"]
    )
    call = rng.choice(
        [
            f"np.array(a{more})",
            f"np.array(a{more})",
            f"np.asarray(a{options})",
            f"np.asarray(a{options})",
            f"np.asanyarray(a{options})",
            f"np.asarray(a, {arguments(rng, dtype, v.order(rng))})",
            f"np.ascontiguousarray(a{v.keywords(rng, dtype=(0.4, dtype))})",
            f"np.asfortranarray(a{v.keywords(rng, dtype=(0.4, dtype))})",
            f"np.asarray_chkfinite(a{v.keywords(rng, dtype=(0.3, dtype), order=(0.3, v.order(rng)))})",
            f"np.require(a, {dtype}, {requirements})",
            f"np.require(a, requirements={requirements})",
            f"np.astype(a, {dtype}{v.keywords(rng, copy=(0.4, copy), device=(0.1, 'None'))})",
            f"np.zeros_like(a{alike})",
            f"np.ones_like(a{alike})",
            f"np.empty_like(a{alike}).shape",
            f"np.full_like(a, {value(rng, ())}{alike})",
            f"np.full({shape_argument(rng, v.shape(rng), unknown=0.02)}, a{v.keywords(rng, dtype=(0.5, dtype), order=(0.3, v.order(rng)))})",
            f"np.zeros({shape_argument(rng, v.shape(rng), unknown=0.02)}{v.keywords(rng, dtype=(0.7, dtype), order=(0.3, v.order(rng)))})",
            f"np.ones({shape_argument(rng, v.shape(rng), unknown=0.02)}{v.keywords(rng, dtype=(0.7, dtype), order=(0.3, v.order(rng)))})",
            f"np.empty({shape_argument(rng, v.shape(rng), unknown=0.02)}{v.keywords(rng, dtype=(0.7, dtype), order=(0.3, v.order(rng)))}).strides",
            f"np.frombuffer(a{v.keywords(rng, dtype=(0.5, dtype), count=(0.3, str(rng.randint(-1, 4))), offset=(0.3, str(rng.randint(-1, 9))))})",
            f"np.fromiter(a, {dtype}{v.keywords(rng, count=(0.3, str(rng.randint(-2, 4))))})",
            f"np.fromfunction(lambda *i: sum(i), {shape_argument(rng, v.shape(rng, 2), unknown=0)}{v.keywords(rng, dtype=(0.5, dtype))})",
            f"np.copyto(b, a{v.keywords(rng, casting=(0.4, rng.choice(CASTING)), where=(0.3, v.array(rng, '?', v.shape(rng, rng.randint(0, 2)))))})",
        ]
    )
    if "frombuffer" in call and has_objects(a):
        a = like
    text = f"a = {a}\n"
    if "copyto" in call:
        text += f"b = {like}\n"
    return f"{text}{call}"


SCALAR_ATTRIBUTES = """
    T base data device dtype flags flat imag itemsize nbytes ndim real shape size strides
    __array_interface__ __array_struct__ __array_priority__ __doc__ foo
""".split()
SCALAR_METHODS = """
    all any argmax argmin argsort astype byteswap choose clip compress conj conjugate copy cumprod
    cumsum diagonal dump dumps fill flatten getfield item max mean min nonzero prod put ravel repeat
    reshape resize round searchsorted setfield setflags sort squeeze std sum swapaxes take tobytes
    tofile tolist trace transpose var view to_device __array__ __array_wrap__ __copy__ __deepcopy__
    __reduce__ __sizeof__ __format__ __bool__ __int__ __float__ __index__ __getitem__ __array_namespace__
    is_integer hex as_integer_ratio bit_count fromhex decode encode upper __round__ __len__ __buffer__
""".split()


def any_scalar(rng):
    """A scalar of any type, as source code."""
    if rng.random() < 0.6:
        return v.scalar(rng)
    dtype = rng.choice([*v.TIMES, *v.STRINGS, *v.STRUCTS, "V4", "O"])
    if isinstance(dtype, str) and dtype[0] in "SU" and rng.random() < 0.7:
        return f"np.{'bytes_' if dtype[0] == 'S' else 'str_'}({v.element(rng, dtype)})"
    return f"np.array([{v.element(rng, dtype)}], {dtype!r})[0]"


@complete
def scalars(rng):
    s = any_scalar(rng)
    dtype = dtype_argument(rng)
    name = rng.choice(SCALAR_ATTRIBUTES)
    method = rng.choice(SCALAR_METHODS)
    odd = v.odd(rng)
    calls = [
        f"s.{name}",
        f"s.{name} = {odd}",
        f"del s.{name}",
        f"s.{method}()",
        f"s.{method}({odd})",
        f"s.{method}({v.odd(rng)}, {v.odd(rng)})",
        f"s.reshape({shape_argument(rng, (1,) * rng.randint(0, 3))}{v.keywords(rng, order=(0.3, v.order(rng)), copy=(0.2, 'True'))})",
        f"s.astype({dtype}{conversion_options(rng)})",
        f"s.view({arguments(rng, dtype)})",
        f"s.item({rng.choice(['', '0', '1', '()', '(0,)', '-1'])})",
        f"s[{rng.choice(['()', '...', 'None', '0', '(..., None)', repr('a'), 'np.newaxis, ...'])}]",
        f"s.round({rng.randint(-3, 3)})",
        f"s.clip({v.number(rng)}, {v.number(rng)})",
        f"s.repeat({rng.randint(0, 3)})",
        f"s.byteswap({rng.choice(['', 'True', 'False'])})",
        f"s.tobytes({arguments(rng, v.order(rng))})",
        f"s.getfield({dtype}, {rng.randint(0, 2)})",
        "bool(s), s.ndim, s.shape, s.strides, s.size, s.itemsize, s.nbytes",
        "int(s)",
        "float(s)",
        "complex(s)",
        "operator.index(s)",
        f"format(s, {rng.choice(FORMAT_SPECS)!r})",
        "len(s)",
        "list(s)",
        # The hash of a NaN is made of its address.
        "'na' in repr(s).lower() or hash(s)",
        "round(s)",
        f"round(s, {rng.randint(-2, 3)})",
        "abs(s), -s, +s",
        "math.floor(s), math.ceil(s), math.trunc(s)",
        "pickle.loads(pickle.dumps(s))",
        f"pickle.loads(pickle.dumps(s, {rng.randint(0, 5)}))",
        "s.__reduce__()",
        f"s.__reduce_ex__({v.maybe_odd(rng, str(rng.randint(0, 5)), 0.1)})",
        f"s.__setstate__({rng.choice(['()', '1', 'None', "(1, (), 'f8', b'')"])})",
        "copy.copy(s)",
        "copy.deepcopy(s)",
        "copy.copy(s) is s, copy.deepcopy(s) is s",
        "memoryview(s)",
        "bytes(memoryview(s))",
        "s.data",
        "s.tobytes(), s.tolist()",
        "{k: x for k, x in s.__array_interface__.items() if k != 'data'}",
        f"s.__array__({arguments(rng, dtype)})",
        "s.real, s.imag",
        "s.flat[0], s.flags, s.base",
        "repr(s), str(s)",
        "s.conj()",
        f"type(s)({v.element(rng, rng.choice(DTYPES))})",
        f"type(s)({v.odd(rng)})",
        "type(s)()",
        f"type(s)({v.odd(rng)}, {v.odd(rng)})",
        "type(s).__name__, type(s).__module__, type(s).__mro__",
        "s.__class_getitem__(int)",
        "s.is_integer()",
        "s.as_integer_ratio()",
        "s.bit_count()",
        "np.ndarray.sum(s)",
        f"s.setflags({rng.choice(['', 'True', 'write=False', '1, 2, 3, 4'])})",
        f"s.__array_wrap__(np.zeros({v.shape(rng, rng.randint(0, 1))}))",
        "s.__array_namespace__() is np",
        f"s.to_device({rng.choice(['cpu', 'gpu', 'CPU'])!r})",
    ]
    call = rng.choice(calls)
    if call.startswith("type(s)("):
        # The memory of new arrays is uninitialised.
        call = f"isinstance(s, np.ndarray) or {call}"
    if call == f"s.{name}" and name in ("__array_interface__", "__array_struct__"):
        call = f"type(s.{name}).__name__"
    if method in ("tofile", "dump") and method in call:
        call = f"s.{method}()"
    if call == "s.dumps()":
        # Texts have their length in front, which depends on the name of the package.
        call = "[(o.name, x) for o, x, _ in pickletools.genops(s.dumps()) if o.name != 'FRAME']"
    return f"s = {s}\n{call}"


def view(rng, shape):
    """An index that makes a view, for an array of a shape."""
    parts = []
    for n in shape:
        chosen = rng.random()
        if chosen < 0.2 and n:
            parts.append(str(rng.randrange(-n, n)))
        elif chosen < 0.8:
            start, stop = (rng.choice(["", rng.randint(-n - 1, n + 1)]) for _ in range(2))
            parts.append(f"{start}:{stop}:{rng.choice([1, 2, 3, -1, -2])}")
        else:
            parts.append(":")
    return ", ".join(parts) or "..."


@complete
def overlap(rng):
    shape = v.shape(rng, rng.choice([1, 2, 2, 3]), 9)
    dtype = rng.choice(["i1", "i2", "i4", "f8", "c16", v.STRUCTS[1], v.STRUCTS[2], "O"])
    text = f"a = np.zeros({shape}, {dtype!r})\n"
    x, y = (f"a[{view(rng, shape)}]" for _ in range(2))
    if isinstance(dtype, list) and rng.random() < 0.7:
        x += f"[{rng.choice([dtype[0][0], dtype[1][0]])!r}]"
        y += f"[{rng.choice([dtype[0][0], dtype[1][0]])!r}]"
    if rng.random() < 0.15:
        x, y = rng.choice([(x, "a.copy()"), ("a", v.odd(rng)), (v.odd(rng), v.odd(rng)), ("a", "a"), (x, f"{y}.copy()")])
    work = rng.choice(["", "", "", ", 0", ", 1", ", -1", ", max_work=10", ", -2", ", 1.5", ", None", ", 2**70"])
    function = rng.choice(["shares_memory", "may_share_memory"])
    if rng.random() < 0.1:
        return text + f"(lambda low, high: high - low)(*np.lib.array_utils.byte_bounds({x}))"
    return text + f"np.{function}({x}, {y}{work})"


MATRIX_METHODS = """
    A A1 H T getA() getA1() getH() getT() tolist() sum() mean() std() var() prod() any() all()
    max() argmax() min() argmin() ptp() squeeze() flatten() ravel() diagonal() trace() copy() real imag
    shape conj() cumsum() cumprod() transpose() round() nonzero() sort() argsort() reshape(-1) view(np.ndarray)
""".split()


@complete
def matrices(rng):
    if rng.random() < 0.15:
        return bmat(rng)
    data = rng.choice(
        [
            subject(rng, v.shape(rng, 2, 3), rng.choice(v.NUMBERS))[0],
            subject(rng)[0],
            repr(rng.choice(["1 2; 3 4", "1, 2; 3, 4", "1", "", "1 2; 3", "a b", "1.5 2j;0 1", ";", "1 2;", "[1 2]"])),
            "[[1, 2], [3, 4]]",
            v.odd(rng),
        ]
    )
    options = v.keywords(rng, dtype=(0.3, dtype_argument(rng)), copy=(0.2, rng.choice(["True", "False"])))
    m = rng.choice([f"np.matrix({data}{options})", f"np.asmatrix({data}{options.replace(', copy=True', '').replace(', copy=False', '')})"])
    other = rng.choice(["m", "m.T", v.number(rng), subject(rng, v.shape(rng, rng.randint(1, 2), 3))[0], "np.asmatrix([1, 2])"])
    method = rng.choice(MATRIX_METHODS)
    reduction = rng.choice(["sum", "mean", "std", "var", "prod", "any", "all", "max", "argmax", "min", "argmin", "ptp", "squeeze", "cumsum"])
    if rng.random() < 0.5:
        # Integers, for which it does not matter in which order they are added and multiplied.
        m = f"np.matrix({v.array(rng, rng.choice(v.INTEGERS), v.shape(rng, 2, 3))})"
        other = rng.choice(["m", "m.T", str(rng.randint(-3, 3)), v.array(rng, "i4", v.shape(rng, rng.randint(1, 2), 3)), "np.asmatrix([1, 2])"])
        return f"m = {m}\n" + rng.choice(
            [
                f"m * {other}",
                f"{other} * m",
                f"m @ {other}",
                f"{other} @ m",
                f"m ** {rng.choice(['2', '0', '3', '0.5', 'm'])}",
                f"m *= {other}",
                "np.matrix([[2, 0], [0, 4]]).I, np.matrix([4]).getI()",
                "np.allclose(m.I, np.linalg.pinv(m.A)), m.I.shape, type(m.I).__name__",
            ]
        )
    call = rng.choice(
        [
            "m",
            f"m.{method}",
            f"m.{reduction}({v.axis(rng, 2, several=0.1)})",
            f"m.{reduction}(axis={v.axis(rng, 2, several=0.1)})",
            f"m.{reduction}({v.axis(rng, 2)}, out=np.zeros({v.shape(rng, 2, 3)}))",
            f"m.sum({v.axis(rng, 2)}, {dtype_argument(rng)})",
            f"m + {other}",
            f"m[{rng.choice(['0', '0, 0', ':, 0', '0, :', '[0]', 'm > 1', '...', 'None', '(0, 0, 0)', '0:1, 0:1', '...', 'np.array(0)'])}]",
            f"m[0] = {rng.choice(['1', '[1, 2]', 'm[0]'])}",
            "repr(m), str(m)",
            "list(m)",
            f"np.{rng.choice(['concatenate', 'vstack', 'hstack', 'block', 'column_stack'])}([m, {other}])",
            # NumPy writes to memory behind the result if there are several.
            f"np.stack([m], {rng.randint(0, 1)})",
            f"np.{rng.choice(['transpose', 'ravel', 'flipud', 'fliplr', 'rot90', 'atleast_3d', 'zeros_like', 'copy', 'diag', 'trace', 'diagonal', 'sum', 'mean', 'sort', 'unstack', 'squeeze', 'nonzero', 'cumsum'])}(m)",
        ]
    )
    return f"m = {m}\n{call}"


def bmat(rng):
    text = rng.choice(["'A B; C D'", "'A, B; A, B'", "'A'", "'A X'", "[[A, B], [C, D]]", "[A, B]", "A", "np.asarray(A)", "'A B; A'", "''"])
    shape = v.shape(rng, 2, 2)
    dtypes = [rng.choice(v.NUMBERS) for _ in range(2)]
    code = "".join(f"{name} = {subject(rng, shape, dtypes[i % 2], ordinary=True)[0]}\n" for i, name in enumerate("ABCD"))
    options = rng.choice(["", "", "", ", {'A': A}", ", {'A': A, 'B': B}, {'C': C, 'D': D}", ", gdict={'A': A}"])
    return f"{code}np.bmat({text}{options})"


@complete
def files(rng):
    chosen = rng.random()
    dtype = dtype_argument(rng)
    separator = rng.choice(SEPARATORS)
    if chosen < 0.35:
        content = rng.choice([file(rng), file(rng), repr(rng.choice([b"1 2 3", b"1,2,3,", b"1.5, 2, x", b"1 2 abc", b"", b" 1", b"1  2\n3 "]))])
        options = v.keywords(
            rng,
            dtype=(0.7, dtype),
            count=(0.4, v.maybe_odd(rng, str(rng.randint(-1, 5)))),
            sep=(0.4, separator),
            offset=(0.3, v.maybe_odd(rng, str(rng.randint(-2, 9)))),
        )
        opened = rng.choice(
            ["name", "name", "open(name, 'rb')", "open(name, 'r+b')", "open(name)", "pathlib.Path(name)", "name.encode()", rng.choice(["io.BytesIO(b'1 2')", v.odd(rng)])]
        )
        if rng.random() < 0.03:
            # It cannot tell a position.
            return f"r, w = os.pipe()\nos.write(w, {content})\nos.close(w)\nwith open(r, 'rb') as f:\n    r = np.fromfile(f{options})\nr"
        if opened.startswith("open"):
            text = f"name = path({content})\nwith {opened} as f:\n"
            if rng.random() < 0.3:
                text += f"    f.read({rng.randint(0, 4)})\n"
            return f"{text}    r = np.fromfile(f{options}), f.tell(), f.read()\nr"
        return f"name = path({content})\nr = np.fromfile({opened}{options})\nr"
    if chosen < 0.6:
        a, shape = subject(rng)
        if rng.random() < 0.8:
            a = without_objects(rng, a, shape)
        options = v.keywords(rng, sep=(0.5, separator), format=(0.4, rng.choice(FORMATS)))
        opened = rng.choice(
            ["name", "pathlib.Path(name)", "open(name, 'r+b')", "open(name, 'r+b')", "open(name, 'ab')", "open(name, 'w')"] * 2
            + ["open(name, 'rb')", "io.BytesIO()"]
        )
        text = f"a = {a}\nname = path({file(rng)})\n"
        if opened.startswith("open"):
            text += f"with {opened} as f:\n    r = a.tofile(f{options}), f.tell()\n"
        else:
            text += f"r = a.tofile({opened}{options})\n"
        return text + "r, open(name, 'rb').read()"
    if chosen < 0.65:
        a, _ = subject(rng)
        return f"a = {a}\nname = path()\na.dump(name)\npickle.load(open(name, 'rb'))"
    if has_objects(dtype):
        dtype = v.dtype(rng)
    size = rng.choice([0, 8, 24, 48])
    options = v.keywords(
        rng,
        dtype=(0.7, dtype),
        mode=(0.8, v.maybe_odd(rng, repr(rng.choice(["r", "c", "r+", "w+", "readonly", "readwrite", "copyonwrite", "write"])), 0.05)),
        offset=(0.4, v.maybe_odd(rng, str(rng.choice([0, 0, 1, 4, 8, 8, 16, 16, 100, -1])))),
        shape=(0.6, shape_argument(rng, v.shape(rng, rng.choice([0, 1, 2]), 3), unknown=0.05)),
        order=(0.3, v.order(rng)),
    )
    if "mode='w" in options and "shape=" not in options and rng.random() < 0.9:
        options += ", shape=(2,)"
    opened = rng.choice(["name", "name", "name", "pathlib.Path(name)", "open(name, 'r+b')", "open(name, 'r+b')", "open(name, 'rb')"])
    after = rng.choice(
        [
            "m, m.offset, m.mode",
            "m, m.filename == name, type(m._mmap).__name__",
            "m[...] = 1\nm.flush()\nopen(name, 'rb').read()",
            "r = m[:1], m[0], m[...], m.T, m + 1, m.sum(), m.copy(), m.reshape(-1), np.asarray(m)\nr, [getattr(x, '_mmap', 0) is None for x in r]",
            "m.base, m.flags.owndata",
            "np.add(m, 1, out=m)",
            "m.view(np.ndarray), m[:0], m.max(), m.astype(float)",
            "repr(m), str(m)",
            "r = np.concatenate([m, m])\nr, type(r)",
            "r = copy.copy(m), copy.deepcopy(m)\nr, [(type(x), x.filename, x._mmap) for x in r]",
            "r = pickle.loads(pickle.dumps(m, 5))\nr, type(r), r.filename, r.mode",
            "m.byteswap(True)\nm.flush()\nopen(name, 'rb').read()",
            "del m\nopen(name, 'rb').read()",
            "m.resize(3, refcheck=False)\nm",
            "r = m[1:]\nr.offset, r.mode, r._mmap is m._mmap, m[None].filename == name, np.shares_memory(r, m)",
            "m.flags.writeable = False\nm.flush()\nm",
        ]
    )
    return f"name = path(bytes(range({size})))\nm = np.memmap({opened}{options})\n{after}"


VERSIONS = ["'2021.12'", "'2022.12'", "'2023.12'", "'2023.12'", "'2024.12'", "'2024.12'", "'2025.12'", "None", "2022", "'x'"]


@complete
def standard(rng):
    chosen = rng.random()
    dtype = rng.choice(v.NUMBERS) if rng.random() < 0.9 else rng.choice(["O", "M8[D]", "S3", v.STRUCTS[1]])
    a, _ = subject(rng, dtype=v.swapped(rng, dtype, 0.05))
    device = rng.choice(["None", "'cpu'"])
    if rng.random() < 0.15:
        device = rng.choice(["'gpu'", "(1, 0)", v.odd(rng)])
    if chosen < 0.15:
        return f"a = {a}\na.__array_namespace__({v.keywords(rng, api_version=(0.7, rng.choice(VERSIONS)))[2:]}) is np"
    if chosen < 0.35:
        kind = rng.choice(
            ["'bool'", "'signed integer'", "'unsigned integer'", "'integral'", "'real floating'", "'complex floating'",
             "'numeric'", "('bool', 'integral')", "('integral', 'x')", "'x'", "()", "None", "1"]
        )  # fmt: skip
        method = rng.choice(["capabilities()", "default_device()", "devices()", f"default_dtypes(device={device})", "default_dtypes()", f"dtypes(device={device})", f"dtypes(kind={kind})", f"dtypes(device={device}, kind={kind})"])
        return f"np.__array_namespace_info__().{method}"
    if chosen < 0.45:
        device = "'cpu'" if rng.random() < 0.7 else device
        return f"a = {a}\na.device, a.to_device({device}{v.keywords(rng, stream=(0.2, rng.choice(['None', 'None', '1'])))}) is a"
    if chosen < 0.5:
        return f"a = {a}\na.__dlpack_device__({rng.choice(['', '', '1'])})"
    options = v.keywords(
        rng,
        max_version=(0.5, rng.choice(["None", "(1, 0)", "(0, 5)", "(1, 1)", "(2, 0)", rng.choice(["1", "(1,)", "'a'", "(1.5, 0)"])])),
        copy=(0.4, v.maybe_odd(rng, rng.choice(["True", "False", "None"]))),
        dl_device=(0.3, rng.choice(["None", "(1, 0)", "(1, 0)", "(1, 0)", "(2, 0)", "(1, 1)", v.odd(rng)])),
        stream=(0.1, rng.choice(["None", "1"])),
    )
    if chosen < 0.65:
        return f"a = {a}\nr = str(a.__dlpack__({options[2:]}))\nr[:24]"
    options = v.keywords(rng, device=(0.3, device), copy=(0.4, rng.choice(["True", "False", "None"])))
    if rng.random() < 0.3:
        other = v.keywords(rng, device=(0.4, rng.choice(["(1, 0)", "(1, 0)", "(2, 0)", "(1, 1)", "(1,)", v.odd(rng)])))
        text = f"p = {rng.choice(['Producer', 'OldProducer'])}({a}{other})\nr = np.from_dlpack(p{options})\n"
        return text + "r, r.strides, np.shares_memory(p.array, r)"
    if rng.random() < 0.9:
        return f"a = {a}\nr = np.from_dlpack(a{options})\nr, r.strides, np.shares_memory(a, r)"
    return f"np.from_dlpack({v.odd(rng)}{options})"


@complete
def leftovers(rng):
    a, shape = subject(rng)
    character = rng.choice(["'?'", "'b'", "'d'", "'D'", "'S1'", "'x'", "'q'", "'O'", "'V'", "'f4'", "1", "None"])
    number = rng.choice([v.number(rng), str(rng.randint(-1000, 1000)), v.odd(rng)])
    small = subject(rng, v.shape(rng, None, 3))[0]
    call = rng.choice(
        [
            f"a = {a}\nb = np.lib.Arrayterator(a, {rng.choice(['1', '2', '3', '5', '8', '9', 'None', '0', '2.5'])})\n"
            + rng.choice(["list(b)", "[x.shape for x in b]", "list(b.flat)", "b.shape, b.start, b.stop, b.step", "b.__array__()", f"list(b[{rng.choice(['1:', '..., 0', '::2', '0', '...', ':, 1:2'])}])"]),
            f"a = np.lib.user_array.container({small}{v.keywords(rng, dtype=(0.2, dtype_argument(rng)), copy=(0.2, 'False'))})\n"
            + rng.choice(["a, str(a)", "len(a), a.shape, a[0]", "a + 1, 2 * a, a - a", "a[0] = 1\na.array", "a.tostring()", "a.astype(float), a.byteswap()", "a == a, a < 1", "a += 1\na.array", "-a, abs(a)", "a.foo", "float(a), int(a)", "a[:1], np.asarray(a)", "a.dtype, a.typecode"]),
            f"a, b = Boxed({small}), {rng.choice(['1', 'np.arange(3)', 'Boxed(np.arange(3))', v.odd(rng)])}\n"
            + rng.choice(["a + b, b + a", "a @ b", "divmod(a, b)", "a < b, b < a", "-a, ~a", "a **= b\na", "b // a", "a & b, b | a", "np.add(a, b), np.add.reduce(a)"]),
            "np.version.version, np.__version__, np.version.short_version, np.version.release",
            f"np.ndim({a})",
            f"np.shape({a})",
            f"np.size({a}, {v.axis(rng, len(shape))})",
            f"np.shape({v.odd(rng)}), np.ndim({v.odd(rng)}), np.size({v.odd(rng)})",
            f"np.isscalar({v.odd(rng)}), np.isscalar({v.number(rng)})",
            f"np.iterable({a}), np.iterable({v.odd(rng)})",
            f"np.isfortran({a})",
            f"np.typename({character})",
            f"np.mintypecode({rng.choice(['[%s, %s]' % (character, character), repr('fd'), repr('gD')])})",
            f"np.base_repr({number}, {arguments(rng, str(rng.randint(-1, 38)), str(rng.randint(-1, 5)))})".replace(", )", ")"),
            f"np.binary_repr({number}, {arguments(rng, rng.choice(['None', '3', '8', '40', '0', '-1']))})".replace(", )", ")"),
            f"np.info({rng.choice(['np.sum', repr('add'), repr('xyz'), 'np.ndarray', 'np.float64', '1', 'np.add', repr('reshape')])}, {arguments(rng, '60')})".replace(", )", ")"),
            # With the address removed.
            f"a = {a}\nout = io.StringIO()\nnp.info(a, output=out)\n[line for line in out.getvalue().splitlines() if 'pointer' not in line]",
            f"np.iscomplexobj({a}), np.isrealobj({a})",
            f"np.lib.array_utils.normalize_axis_index({v.integer(rng, rng.randint(-5, 5))}, {rng.randint(0, 5)})",
            f"np.lib.array_utils.normalize_axis_index({v.odd(rng)}, {v.odd(rng)}, {v.odd(rng)})",
            f"np.lib.array_utils.normalize_axis_tuple({axes(rng, 3)}, {rng.randint(0, 5)}{v.keywords(rng, argname=(0.3, repr('x')), allow_duplicate=(0.3, 'True'))})",
            f"np.common_type({a}, {subject(rng)[0]})",
            f"np.real_if_close({a}, {rng.choice(['1', '100', '0.1', '1e20'])})",
            f"np.real({a}), np.imag({a})",
            f"np.array_equal({a}, {subject(rng, shape)[0]}{v.keywords(rng, equal_nan=(0.3, 'True'))})",
            f"np.array_equiv({a}, {subject(rng, v.broadcastable(rng, shape))[0]})",
        ]
    )
    return call


GENERAL = [shapes, chains, conversions, joining, splitting, repeating, broadcasting, creation]


def references(rng):
    """Code with elements that are objects, and how many references to two of them are left."""
    text = ""
    while "10**30" not in text:
        text = rng.choice([*GENERAL, attributes, protocols, scalars, matrices])(rng)
    return v.counting_references(text)


# What an object can do to the array that it is an argument for. The dtype and the number of
# dimensions must stay: NumPy goes on with the old ones, and then uses memory that it has freed.
ACTIONS = ["a.fill(1)", "a.setflags(write=False)", "a.byteswap(True)", "a.sort()", "setattr(a, 'shape', a.shape[::-1])"]


def changing(rng):
    """Code with an integer that does something to the array `a` when it is converted."""
    while True:
        lines = rng.choice([*GENERAL, attributes, matrices])(rng).split("\n")
        first = next((i for i, line in enumerate(lines) if line.startswith("a = ")), len(lines))
        for i in rng.sample(range(first + 1, len(lines)), max(len(lines) - first - 1, 0)):
            line = v.interrupted(rng, lines[i], ACTIONS)
            if line:
                return "\n".join([*lines[:i], line, *lines[i + 1 :]])


GROUPS = {
    shapes: 4,
    chains: 5,
    attributes: 4,
    conversions: 5,
    protocols: 3,
    constructor: 2,
    joining: 4,
    splitting: 1,
    repeating: 2,
    broadcasting: 2,
    creation: 4,
    scalars: 4,
    overlap: 1,
    matrices: 2,
    files: 2,
    standard: 2,
    leftovers: 2,
    references: 1,
    changing: 2,
    printing.case: 6,
    subclasses.case: 5,
}


def case(rng):
    return rng.choices(list(GROUPS), GROUPS.values())[0](rng)
