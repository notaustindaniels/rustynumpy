"""Classes that take part in what NumPy does: subclasses of ndarray, and objects that can be
converted to arrays or that override functions.

Checklist:

* ``results``: subclasses with __array_finalize__, __array_wrap__, __array_priority__ and
  attributes, in functions with one or more arrays and an output
* ``overrides``: __array_function__ in every function that can be overridden, and __array_ufunc__
* ``dispatcher``: numpy.testing.overrides, __array_function__ called directly
* ``ducks``: __array__ in old and new forms, __array_interface__, __array_struct__, sequences
* the other areas use `dressed` arrays and `duck` objects as well
"""

import ast
import functools
import inspect
import re

import numpy
import values as v
from numpy.testing.overrides import get_overridable_numpy_array_functions

# Classes that code can use: `complete` adds the definitions of those that it mentions.
CLASSES = {
    "Plain": """
class Plain(np.ndarray):
    pass
""",
    # Its attributes tell how many steps there were from the first one.
    "Info": """
class Info(np.ndarray):
    def __array_finalize__(self, obj):
        self.steps = getattr(obj, "steps", 0) + 1
        self.origin = type(obj).__name__
""",
    # Tells what each new array looks like when it is made. Nobody compares variables with such
    # names, so that this does not matter if something fails: NumPy can have made arrays by then
    # that it does not return.
    "Logged": """
__log__ = []
class Logged(np.ndarray):
    def __array_finalize__(self, obj):
        __log__.append((type(obj).__name__, self.shape, self.strides, self.dtype, self.base is None))
""",
    "Wrapping": """
wraps = []
class Wrapping(np.ndarray):
    __array_priority__ = 3.0
    def __array_wrap__(self, array, context=None, return_scalar=False):
        names = context and (context[0].__name__, len(context[1]), context[2])
        wraps.append((type(array).__name__, array.shape, names, return_scalar))
        return super().__array_wrap__(array, context, return_scalar)
""",
    # The signature before NumPy 2.
    "OldWrapping": """
class OldWrapping(np.ndarray):
    __array_priority__ = 2
    def __array_wrap__(self, array):
        return ("wrapped", array.shape)
""",
    "Never": """
class Never(np.ndarray):
    def __array_finalize__(self, obj):
        if obj is not None and self.size == 3:
            raise RuntimeError("never")
""",
    "NoFinalize": """
class NoFinalize(np.ndarray):
    __array_finalize__ = None
""",
    # Behaves like some matrix classes.
    "Flat": """
class Flat(np.ndarray):
    def __getitem__(self, index):
        return np.asarray(self)[index]
    def reshape(self, *args, **kwargs):
        return "reshaped"
""",
    "Ufunc": """
class Ufunc(np.ndarray):
    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        inputs = [x.view(np.ndarray) if isinstance(x, Ufunc) else x for x in inputs]
        return ufunc.__name__, method, getattr(ufunc, method)(*inputs, **kwargs)
""",
    "Duck": """
class Duck:
    def __array_function__(self, func, types, args, kwargs):
        return func.__module__, func.__name__, sorted(t.__name__ for t in types), args, kwargs
    def __repr__(self):
        return "Duck()"
""",
    "Refusing": """
class Refusing:
    def __array_function__(self, func, types, args, kwargs):
        return NotImplemented
    def __repr__(self):
        return "Refusing()"
""",
    "Failing": """
class Failing(np.ndarray):
    def __array_function__(self, func, types, args, kwargs):
        raise LookupError(func.__name__)
""",
    "Calling": """
calls = []
class Calling(np.ndarray):
    def __array_function__(self, func, types, args, kwargs):
        calls.append((func.__name__, [t.__name__ for t in types]))
        return super().__array_function__(func, types, args, kwargs)
""",
    "Array": """
class Array:
    def __init__(self, array):
        self.array = array
    def __array__(self, dtype=None, copy=None):
        return np.array(self.array, dtype=dtype, copy=copy)
    def __repr__(self):
        return f"Array({self.array!r})"
""",
    "OldArray": """
class OldArray:
    def __init__(self, array):
        self.array = array
    def __array__(self, dtype=None):
        return self.array if dtype is None else self.array.astype(dtype)
    def __repr__(self):
        return f"OldArray({self.array!r})"
""",
    "BareArray": """
class BareArray:
    def __init__(self, result):
        self.result = result
    def __array__(self):
        return self.result
    def __repr__(self):
        return f"BareArray({self.result!r})"
""",
    "BrokenArray": """
class BrokenArray:
    def __init__(self, error):
        self.error = error
    def __array__(self, dtype=None, copy=None):
        raise self.error
    def __repr__(self):
        return f"BrokenArray({self.error!r})"
""",
    "Interface": """
class Interface:
    def __init__(self, array, **changes):
        self.array = array
        self.__array_interface__ = {**array.__array_interface__, **changes}
    def __repr__(self):
        return "Interface()"
""",
    "Struct": """
class Struct:
    def __init__(self, array):
        self.array = array
        self.__array_struct__ = array.__array_struct__
    def __repr__(self):
        return "Struct()"
""",
    "Buffer": """
class Buffer:
    def __init__(self, array):
        self.array = array
    def __buffer__(self, flags):
        return memoryview(self.array)
    def __repr__(self):
        return "Buffer()"
""",
    "Producer": """
class Producer:
    def __init__(self, array, device=(1, 0)):
        self.array, self.device = array, device
    def __dlpack_device__(self):
        return self.device
    def __dlpack__(self, **options):
        self.options = options
        return self.array.__dlpack__(**options)
""",
    # The protocol of old versions.
    "OldProducer": """
class OldProducer:
    def __init__(self, array, device=(1, 0)):
        self.array, self.device = array, device
    def __dlpack_device__(self):
        return self.device
    def __dlpack__(self, stream=None):
        self.stream = stream
        return self.array.__dlpack__(stream=stream)
""",
    # The example in the documentation of the class.
    "Boxed": """
class Boxed(np.lib.mixins.NDArrayOperatorsMixin):
    def __init__(self, value):
        self.value = np.asarray(value)
    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        out = kwargs.get("out", ())
        if not all(isinstance(x, (np.ndarray, int, float, Boxed)) for x in inputs + out):
            return NotImplemented
        inputs = [x.value if isinstance(x, Boxed) else x for x in inputs]
        if out:
            kwargs["out"] = tuple(x.value if isinstance(x, Boxed) else x for x in out)
        result = getattr(ufunc, method)(*inputs, **kwargs)
        return tuple(map(Boxed, result)) if type(result) is tuple else Boxed(result)
    def __repr__(self):
        return f"Boxed({self.value!r})"
""",
    "Sequence": """
class Sequence:
    def __init__(self, *items):
        self.items = items
    def __len__(self):
        return len(self.items)
    def __getitem__(self, index):
        return self.items[index]
    def __repr__(self):
        return f"Sequence{self.items!r}"
""",
    "BadSequence": """
class BadSequence:
    def __init__(self, length, error):
        self.length, self.error = length, error
    def __len__(self):
        if isinstance(self.length, Exception):
            raise self.length
        return self.length
    def __getitem__(self, index):
        raise self.error
    def __repr__(self):
        return f"BadSequence({self.length!r}, {self.error!r})"
""",
    "Scalar": """
class Scalar:
    def __init__(self, value):
        self.value = value
    def __float__(self):
        return float(self.value)
    def __int__(self):
        return int(self.value)
    def __index__(self):
        return int(self.value)
    def __complex__(self):
        return complex(self.value)
    def __bool__(self):
        return bool(self.value)
    def __repr__(self):
        return f"Scalar({self.value!r})"
""",
}

SUBCLASSES = ["Plain", "Info", "Info", "Logged", "Wrapping", "Flat", "Ufunc", "Calling", "np.matrix", "np.recarray", "np.memmap"]
# With these, almost everything fails.
ANNOYING = ["OldWrapping", "Never", "NoFinalize"]


MODULES = "array copy ctypes datetime decimal fractions io math operator os pathlib pickle pickletools sys".split()


def complete(generator):
    """Adds to the code of a generator the imports and the definitions of classes that it needs."""

    @functools.wraps(generator)
    def generate(rng):
        text = generator(rng)
        modules = [name for name in MODULES if re.search(rf"(?<![\w.]){name}\.(?!shape)", text)]
        classes = [name for name in CLASSES if re.search(rf"\b{name}\b", text)]
        if "Logged" in classes:
            text = with_log(text)
        text = "".join(CLASSES[name].lstrip("\n") for name in classes) + text
        return "".join(f"import {name}\n" for name in modules) + text

    return generate


def with_log(text):
    """Code whose last value also tells what `Logged` has seen."""
    last = ast.parse(text).body[-1]
    if not isinstance(last, ast.Expr):
        return f"{text}\n__log__"
    lines = text.split("\n")
    lines[last.lineno - 1] = f"value = {lines[last.lineno - 1]}"
    return "\n".join([*lines, "value, __log__"])


def dressed(rng, text, classes=None):
    """An array as an instance of a subclass."""
    chosen = rng.choice(classes or (SUBCLASSES if rng.random() < 0.96 else ANNOYING))
    if chosen == "np.ma" or rng.random() < 0.05:
        return f"np.ma.array({text})"
    return f"{text}.view({chosen})"


def duck(rng):
    """An object of a class that is not a subclass of ndarray, but can be converted to an array."""
    dtype = rng.choice([*v.NUMBERS, *v.TIMES, *v.STRINGS, "O", *v.STRUCTS])
    array = v.array(rng, dtype, v.shape(rng))
    chosen = rng.choice(
        ["Array", "Array", "OldArray", "BareArray", "BrokenArray", "Interface", "Interface", "Struct", "Buffer", "Sequence", "Sequence", "BadSequence", "Scalar"]
    )
    if chosen == "BrokenArray":
        return f"BrokenArray({error(rng)})"
    if chosen == "BareArray" and rng.random() < 0.5:
        return f"BareArray({v.odd(rng)})"
    if chosen == "Sequence":
        items = ", ".join(rng.choice([v.number(rng), "[1, 2]", "Sequence(1, 2)", v.odd(rng)]) for _ in range(rng.randint(0, 3)))
        return f"Sequence({items})"
    if chosen == "BadSequence":
        return f"BadSequence({rng.choice(['2', '-1', '0', error(rng)])}, {error(rng)})"
    if chosen == "Scalar":
        return f"Scalar({v.number(rng)})"
    if chosen == "Struct" and dtype[0] == "U":
        # NumPy reads four times as much memory as there is.
        chosen = "Interface"
    changes = ""
    if chosen == "Interface" and rng.random() < 0.6:
        key = rng.choice(["shape", "typestr", "descr", "data", "strides", "version", "offset", "mask"])
        values = {
            "shape": ["None", "3", "()", "(1,)", "[1, 1]", "(0,)", "('a',)", "(-1,)"],
            "typestr": ["None", "'<i4'", "'|S1'", "'x'", "''", "b'<f8'", "'|V8'", "1"],
            "descr": ["None", "[]", "[('', '<f8')]", "[('a', '<f8')]", "1", "[('a', '<i4'), ('b', '<i4')]"],
            "data": ["None", "bytes(range(24))", "np.arange(9).data", "1", "()", "'x'", "(0,)", "(b'a', False)", "bytearray(30)", "bytes(8)"],
            "strides": ["None", "()", "(1,)", "3", "('a',)", "(0,)"],
            "version": ["2", "None", "'x'"],
            "offset": ["0", "1", "'x'", "None", "-1"],
            "mask": ["None"],
        }
        changes = f", {key}={rng.choice(values[key])}"
        # Only objects that own enough memory: an address must not be read beyond its end. And
        # no bytes in the place of objects.
        array = "np.arange(3.0)"
        if key in ("shape", "strides") or "S1" in changes:
            array = "np.zeros(1)"
    return f"{chosen}({array}{changes})"


def error(rng):
    return rng.choice(["TypeError('t')", "ValueError('v')", "AttributeError('a')", "IndexError('i')", "KeyError('k')", "RuntimeError('r')", "RecursionError('r')", "MemoryError()"])


def array(rng, shape=None, classes=None):
    """An instance of a subclass, with a dtype that many functions accept.

    The numbers are such that products are exact: these cases are not about values.
    """
    shape = v.shape(rng, None, 3) if shape is None else shape
    if rng.random() < 0.06:
        return dressed(rng, v.array(rng, v.STRUCTS[1], shape, 0.3), classes)
    dtype = rng.choice([*v.NUMBERS, "f8", "i8", "f8", "O", "M8[D]", "S3"])
    return dressed(rng, v.whole(rng, dtype, shape, 0.3), classes)


ONE_ARRAY = """
    a.copy() a.T a.ravel() a.flatten() a[0] a[...] a[()] a[:1] a[a==a] a[[0]] a.real a.imag a.squeeze()
    a.reshape(-1) a.view() a.view(np.ndarray) a.view(Info) a.astype(float) a.byteswap() a.sum() a.sum(0)
    a.sum(axis=0,keepdims=True) a.max(0) a.argmax() a.argmax(0) a.cumsum() a.mean(0) a.std() a.any() a.all(0)
    a.take([0]) a.take(0) a.repeat(2) a.diagonal() a.trace() a.nonzero() a.round() a.clip(0,1) a.conj() a.sort()
    a.argsort() a.dot(a) a.choose([a,a]) a.compress([True]) a.searchsorted(1) a.item(0) a.tolist() a.swapaxes(0,-1)
    a.ptp() a.prod(0) a.min(0) a.var(0) a.cumprod(0) a.partition(0) a.argpartition(0) a.getfield('i1') a.flat
    a+1 a+a 1-a -a abs(a) a==a a@a a//2 divmod(a,2) a**2 ~a a.__array_wrap__(np.zeros(3)) a.__array__()
    np.sqrt(a) np.add(a,a) np.modf(a) np.add.reduce(a) np.add.accumulate(a) np.add.outer(a,a) np.add.reduceat(a,[0])
    np.negative(a,out=a) np.sin(a) np.isfinite(a) np.maximum(a,0) np.multiply(2,a) np.frexp(a) np.sum(a) np.sum(a,0)
    np.sum(a,axis=0,keepdims=True) np.mean(a,0) np.sort(a) np.argsort(a) np.concatenate([a,a]) np.concatenate((a,np.zeros(3)))
    np.stack([a,a]) np.vstack([a,a]) np.hstack([a,a]) np.dstack([a,a]) np.column_stack([a,a]) np.block([a,a]) np.where(a,a,a)
    np.where(a) np.split(a,1) np.array_split(a,2) np.unstack(a) np.tile(a,2) np.repeat(a,2) np.repeat(a,2,0) np.roll(a,1) np.rot90(a)
    np.flip(a) np.fliplr(a) np.flipud(a) np.expand_dims(a,0) np.squeeze(a) np.moveaxis(a,0,-1) np.rollaxis(a,0) np.transpose(a)
    np.atleast_1d(a) np.atleast_2d(a) np.atleast_3d(a) np.broadcast_to(a,(2,)+a.shape) np.broadcast_to(a,(2,)+a.shape,subok=True)
    np.broadcast_arrays(a,1) np.broadcast_arrays(a,1,subok=True) np.array(a) np.array(a,subok=True) np.array(a,copy=None,subok=True)
    np.array(a,ndmin=3,subok=True) np.array(a,copy=None,subok=True,ndmin=3) np.asarray(a) np.asanyarray(a) np.asanyarray(a,dtype=complex) np.ascontiguousarray(a)
    np.asfortranarray(a) np.require(a,requirements='E') np.require(a,None,['F']) np.copy(a) np.copy(a,subok=True) np.zeros_like(a)
    np.zeros_like(a,subok=False) np.full_like(a,1) np.ones_like(a,shape=(2,)) np.empty_like(a,dtype=int).shape np.resize(a,(2,2)) np.ravel(a) np.reshape(a,-1)
    np.append(a,a) np.insert(a,0,1) np.delete(a,0) np.diag(a) np.diagonal(a) np.tril(a) np.triu(a) np.trace(a) np.diff(a) np.ediff1d(a) np.gradient(a)
    np.take(a,0) np.take(a,[0]) np.compress([1],a) np.choose(a,[a,a]) np.unique(a) np.bincount(a) np.cumsum(a) np.cumprod(a,0) np.clip(a,0,1) np.round(a) np.around(a,1)
    np.dot(a,a) np.inner(a,a) np.outer(a,a) np.matmul(a,a) np.tensordot(a,a,1) np.einsum('...->...',a) np.einsum('i->',a) np.kron(a,a) np.vdot(a,a) np.cross(a,a)
    np.real(a) np.imag(a) np.angle(a) np.nan_to_num(a) np.isclose(a,a) np.allclose(a,a) np.array_equal(a,a) np.linalg.norm(a) np.linalg.inv(a) np.fft.fft(a) np.median(a) np.percentile(a,50)
    np.average(a) np.ptp(a) np.std(a) np.var(a,0) np.argwhere(a) np.nonzero(a) np.count_nonzero(a) np.flatnonzero(a) np.searchsorted(a,1) np.partition(a,0) np.lexsort((a,a))
    np.packbits(a) np.interp(a,[0,1],[0,1]) np.pad(a,1) np.apply_along_axis(sum,0,a) np.vectorize(abs)(a) np.fromiter(a,float) np.lib.stride_tricks.as_strided(a) np.lib.stride_tricks.as_strided(a,subok=True)
    np.lib.stride_tricks.sliding_window_view(a,1) np.lib.stride_tricks.sliding_window_view(a,1,subok=True) np.nditer(a).operands[0] np.nditer(a,flags=['refs_ok']).itviews np.fix(a) np.sinc(a) np.i0(a) np.linalg.matrix_transpose(a)
    np.putmask(a,a==a,1) np.put(a,0,1) np.place(a,a==a,[1]) np.copyto(a,1) np.fill_diagonal(a,1) np.shares_memory(a,a) np.can_cast(a,int) np.result_type(a,1) np.matrix(a) np.asmatrix(a)
    np.positive(a) np.logical_not(a) np.equal(a,a) np.add(a,a,dtype=object) np.sum(a,dtype=object) np.str_(a) repr(a) str(a) format(a) list(a) len(a) bool(a) float(a) a.dumps()[:1] a.__reduce__()[1:] a.tobytes()
    a.__copy__() a.__deepcopy__({}) a.fill(1) a.resize((2,2),refcheck=False) a.setflags(write=False) a.put(0,1) a.mT a.base a.data a.dtype a.nbytes hash(a) np.ma.array(a) np.ma.asanyarray(a) np.rec.array(a) np.char.upper(a) np.strings.str_len(a)
""".split()
TWO_ARRAYS = """
    a+b a*b a-b a/b a==b a<b a@b a//b a**b a&b a+=b a[...]=b np.add(a,b) np.add(b,a) np.maximum(a,b) np.arctan2(a,b) np.divmod(a,b) np.add(a,b,out=b) np.add(a,b,out=a)
    np.add.outer(a,b) np.add(a,b,where=a==a,out=b) np.concatenate([a,b]) np.concatenate([b,a]) np.concatenate([a,b],axis=None) np.stack([a,b]) np.vstack([a,b]) np.hstack([a,b])
    np.dstack([a,b]) np.column_stack([a,b]) np.block([[a,b]]) np.append(a,b) np.where(a==a,a,b) np.choose([0],[a,b]) np.select([a==a],[b]) np.dot(a,b) np.matmul(a,b) np.inner(a,b)
    np.outer(a,b) np.vdot(a,b) np.tensordot(a,b,0) np.einsum('...,...',a,b) np.kron(a,b) np.cross(a,b) np.copyto(a,b) np.array_equal(a,b) np.allclose(a,b) np.isclose(a,b)
    np.broadcast_arrays(a,b) np.broadcast_arrays(a,b,subok=True) np.broadcast(a,b).shape np.nditer([a,b]).operands np.may_share_memory(a,b) np.result_type(a,b) np.append(a,b,0) np.insert(a,0,b)
    np.take(a,b) a.take(b) a[b] np.searchsorted(a,b) np.digitize(a,b) np.interp(a,b,b) np.isin(a,b) np.union1d(a,b) np.linalg.solve(a,b) np.polyval(a,b) np.hypot(a,b) np.sum(a,out=b) np.sum(a,axis=0,out=b)
    np.sqrt(a,out=b) np.sqrt(a,out=(b,)) np.sqrt(a,b) np.modf(a,out=(b,None)) np.cumsum(a,out=b) np.clip(a,b,b) np.clip(a,0,1,out=b) np.round(a,1,b) a.dot(b) a.conj(b) a.mean(0,out=b) np.matmul(a,b,out=b)
    np.array([a,b]) np.array([a,b],dtype=object) np.asanyarray([a,b]) a.__array_wrap__(b) a.__array_wrap__(b,None,True) b.__array_wrap__(a[()]) np.lexsort((a,b)) np.meshgrid(a,b) np.ix_(a,b) np.r_[a,b] np.c_[a,b]
""".split()


def call_with(rng, calls, arrays):
    """One of the calls. NumPy writes to memory of others when it stacks matrices, which never
    have the third axis that it expects."""
    while True:
        call = rng.choice(calls)
        if not (re.match(r"np\.d?stack", call) and "np.matrix" in arrays):
            return call


# Results of LAPACK, and of functions that use it.
ROUNDED = re.compile(r"linalg|polyfit")


@complete
def results(rng):
    """Functions with instances of subclasses."""
    shape = v.shape(rng, None, 3)
    text = f"a = {array(rng, shape)}\n"
    calls = ONE_ARRAY
    if rng.random() < 0.45:
        other = v.broadcastable(rng, shape)
        b = v.whole(rng, rng.choice(v.NUMBERS), other) if rng.random() < 0.3 else array(rng, other)
        text += f"b = {b}\n"
        calls = TWO_ARRAYS
    call = call_with(rng, calls, text)
    is_statement = re.match(r"a(\[\.\.\.\]|\+)?=(?!=)", call)
    text += call if is_statement else f"r = {call}\nr"
    return text + ("  # close: 1e-9" if ROUNDED.search(call) else "")


FUNCTIONS = sorted(
    {
        f"{f.__module__.replace('numpy', 'np', 1)}.{f.__name__}"
        for f in get_overridable_numpy_array_functions()
        # These write files.
        if not f.__name__.startswith("save")
    }
)


def parameters(name):
    """The parameters of an overridable function."""
    function = numpy
    for part in name.split(".")[1:]:
        function = getattr(function, part)
    return list(inspect.signature(function).parameters.values())


@complete
def overrides(rng):
    """Calls of overridable functions with objects that override them."""
    name = rng.choice(FUNCTIONS)
    several = ["Duck()", "Refusing()", "np.arange(3).view(Failing)", "np.arange(3).view(Calling)", "np.arange(3).view(Plain)"]
    kinds = [rng.choice(several[:2])] if rng.random() < 0.6 else rng.sample(several, rng.randint(1, 3))
    positional, named = [], []
    for i, p in enumerate(parameters(name)):
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        required = p.default is p.empty
        if not required and rng.random() < 0.7:
            continue
        chosen = rng.random()
        if i == 0 or chosen < 0.3:
            text = rng.choice(kinds)
            if rng.random() < 0.25:
                text = f"[{text}, {rng.choice([*kinds, 'np.zeros(2)', '1'])}]"
        else:
            text = v.odd(rng) if chosen < 0.5 else rng.choice(["1", "0", "np.arange(3)", "[1, 2]", "int", "None"])
        if required and p.kind != p.KEYWORD_ONLY and not named and rng.random() < 0.95:
            positional.append(text)
        else:
            named.append(f"{p.name}={text}")
    extra = rng.choice(["foo", "axis", "like", "out", "dtype"])
    if rng.random() < 0.05 and not any(text.startswith(extra) for text in named):
        named.append(f"{extra}=1")
    text = f"{name}({', '.join(positional + named)})"
    return text + ("  # close: 1e-9" if ROUNDED.search(name) else "")


@complete
def dispatcher(rng):
    """The machinery itself."""
    name = rng.choice(FUNCTIONS)
    a = rng.choice(["np.arange(3)", "np.arange(3).view(Plain)", "np.arange(3).view(Calling)", "Duck()", v.odd(rng)])
    types = rng.choice(["(np.ndarray,)", "[np.ndarray]", "(Plain, np.ndarray)", "(Duck,)", "()", "None", "(int,)", "iter([np.ndarray])", "1"])
    args = rng.choice(["(np.arange(3),)", "()", "[np.arange(3)]", "([np.arange(3), np.arange(3)],)", "None", "(1, 2)"])
    keywords = rng.choice(["{}", "{}", "None", "{'axis': 0}", "[]"])
    return rng.choice(
        [
            f"({a}).__array_function__({name}, {types}, {args}, {keywords})",
            f"np.ndarray.__array_function__({a}, {name}, {types}, {args}, {keywords})",
            f"np.testing.overrides.allows_array_function_override({name})",
            f"np.testing.overrides.allows_array_ufunc_override({rng.choice([name, 'np.add', 'np.sin', '1'])})",
            f"{name}.__name__, {name}.__module__, {name}.__qualname__",
            f"{name}._implementation(np.arange(3))",
            f"{name}.__wrapped__",
            f"{name}.__get__(1, int)",
            f"repr({name}).split(' at ')[0], type({name}).__name__",
            f"np.add(np.arange(3).view(Ufunc), {a})",
            f"np.add.reduce(np.arange(3).view(Ufunc))",
            f"np.arange(3).view(Ufunc) + {a}",
            f"np.array({a}, like={rng.choice(['Duck()', 'Refusing()', 'np.arange(3).view(Calling)', '1', 'None'])})",
            f"np.{rng.choice(['zeros', 'ones', 'empty', 'eye', 'identity', 'tri', 'arange'])}({rng.choice(['3', '(1, 2)', v.odd(rng)])}, like={rng.choice(['Duck()', 'Refusing()', 'np.arange(3).view(Plain)'])})",
        ]
    )


@complete
def ducks(rng):
    x = duck(rng)
    call = rng.choice(
        [
            "np.array(x)",
            "np.asarray(x)",
            "np.array([x, x])",
            "np.array([x, 1])",
            "np.array(x, copy=False)",
            "np.asarray(x, copy=True)",
            f"np.array(x, dtype={v.dtype(rng)})",
            f"np.array([x], dtype={v.dtype(rng, ['O', 'f8', 'i4', 'U3'])})",
            f"np.asarray(x, {v.dtype(rng)}, order={v.order(rng)})",
            "np.add(x, 1)",
            "np.arange(3) + x",
            "x + np.arange(3)",
            "np.float64(1) * x",
            "np.concatenate([x, x])",
            "a = np.zeros(3)\na[...] = x\na",
            "a = np.zeros(3, object)\na[0] = x\na",
            "a = np.zeros((2, 3), 'i4')\na[0] = x\na",
            "np.arange(9)[x]",
            "np.arange(3) == x",
            "np.sum(x)",
            "np.shape(x), np.ndim(x), np.size(x)",
            "np.zeros(3).fill(x)",
            "np.full(3, x)",
            "np.stack([x, x])",
            "np.isscalar(x), np.iterable(x)",
            "np.dtype(x)",
            "np.min_scalar_type(x)",
            "np.result_type(x, 1.5)",
            "np.broadcast_to(x, (2, 3))",
            "np.float32(x)",
            "np.str_(x)",
            "np.zeros(x)",
            "np.arange(x)",
        ]
    )
    return f"x = {x}\n{call}"


GROUPS = {results: 8, overrides: 3, dispatcher: 1, ducks: 3}


def case(rng):
    return rng.choices(list(GROUPS), GROUPS.values())[0](rng)
