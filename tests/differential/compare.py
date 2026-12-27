#!/usr/bin/env python3
"""Runs the same code with NumPy and with rustynumpy, and compares what happens.

    python tools/dev.py python tests/differential/compare.py code 'np.arange(6).reshape(2, 3).sum(axis=1)'
    python tools/dev.py python tests/differential/compare.py cases
    python tools/dev.py python tests/differential/compare.py fuzz ufuncs --seconds 60

Code is what one would type into a cell of a notebook. Both packages run it in a
namespace of their own, in which ``np`` is the package. They must agree about

* the value of the last line, if that is an expression, and the variables whose names do
  not begin with ``_``: the type, dtype, shape, strides, flags and elements of arrays, and
  all this inside of containers;
* the exception and its message, the warnings, and what the code prints.

``code`` shows both results. ``cases`` runs the code in ``cases/*.py``, which is there
because it once made a difference. If NumPy crashes, the beginning of the right result is
written there instead (``CRASHES``). ``fuzz`` makes up code: ``areas/NAME.py`` has a
function ``case(rng)`` that returns some. It reports each kind of difference once, with
the smallest code that shows it. Crashes and endless loops count as differences.
``fuzz NAME.FUNCTION`` takes another function of the file, for code of one sort only.

A comment ``# ulps: 4`` in the code allows this distance between floating-point numbers.
``# close: 1e-9`` allows errors of this size, compared to 1 or to the largest number in the
array: for results of matrix factorizations, which depend on how BLAS and LAPACK round.
Differences that are intended are in ``known.py``.
"""

import argparse
import ast
import atexit
import collections
import contextlib
import contextvars
import dataclasses
import faulthandler
import gzip
import importlib
import io
import json
import mmap
import os
import random
import re
import resource
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import types
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent

# What the environment of a process has to say when it starts.
ENVIRONMENT = {
    # With AVX-512, NumPy calculates many functions with a library of Intel, whose results
    # differ in the last bits. Without it both use the same algorithms.
    "NPY_DISABLE_CPU_FEATURES": "X86_V4 AVX512_ICL AVX512_SPR",
    # What becomes of zeros with a sign, infinities and NaN depends on the processor, too.
    "OPENBLAS_CORETYPE": "Haswell",
    # Threads do not help with small arrays.
    "OPENBLAS_NUM_THREADS": "1",
    # All memory comes from `malloc`, which can fill it with garbage (see garbage.py).
    "PYTHONMALLOC": "malloc",
    "GLIBC_TUNABLES": "glibc.malloc.tcache_count=0",
}

# The seconds after which a piece of code counts as an endless loop, and the memory that
# a process may use.
PATIENCE = 15
MEMORY = 4 << 30
# Lists and arrays can contain themselves. What is deeper than this is not compared.
NESTING = 30


# Running code ----------------------------------------------------------------

Outcome = collections.namedtuple("Outcome", "value variables error warnings output")
TOLERANCE = re.compile(r"# (ulps|close): ([\d.e-]+)")


class Code:
    """Some statements and maybe an expression, compiled once for both packages."""

    def __init__(self, text):
        self.text = text
        tree = ast.parse(text)
        self.expression = None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            if tree.body and isinstance(tree.body[-1], ast.Expr):
                last = ast.Expression(tree.body.pop().value)
                self.expression = compile(last, "<code>", "eval")
            self.statements = compile(tree, "<code>", "exec") if tree.body else None
        found = TOLERANCE.search(text)
        self.tolerance = {found[1]: float(found[2])} if found else {}

    def run(self, np, prepare=lambda: None):
        # The settings of NumPy are context variables, so they end with the code.
        context = contextvars.Context()
        context.run(prepare)
        return context.run(self._run, np)

    def _run(self, np):
        if "random" in self.text:
            np.random.seed(12345)
        helpers = helpers_for(np)
        empty_folder()
        namespace = {"__name__": "__main__", "np": np, **helpers}
        value = error = None
        output = io.StringIO()
        with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stdout(output):
            warnings.simplefilter("always")
            try:
                if self.statements:
                    exec(self.statements, namespace)
                if self.expression:
                    value = eval(self.expression, namespace)
            except (KeyboardInterrupt, SystemExit):
                raise
            except BaseException as e:  # a panic is no Exception
                error = e.with_traceback(None)
        variables = {
            k: v
            for k, v in namespace.items()
            if not (k.startswith("_") or k in helpers or isinstance(v, types.ModuleType))
        }
        # Those about open files depend on the garbage collector, and may be about other code.
        caught = [w for w in caught if w.category is not ResourceWarning]
        messages = [(w.category.__name__, clean(str(w.message))) for w in caught]
        return Outcome(value, variables, error, messages, clean(output.getvalue()))


@dataclasses.dataclass(frozen=True)
class Index:
    """An object that can take the place of an integer, but is none.

    It can do something when it is converted, like changing the array that it is an index for.
    """

    value: int
    action: object = dataclasses.field(default=None, repr=False, compare=False)

    def __index__(self):
        if self.action:
            self.action()
        return self.value


@dataclasses.dataclass(frozen=True)
class Number:
    """An object that can become any of Python's numbers, but is no index."""

    value: object

    def __bool__(self):
        return bool(self.value)

    def __int__(self):
        return int(self.value)

    def __float__(self):
        return float(self.value)

    def __complex__(self):
        return complex(self.value)


class Sequence:
    """A sequence that is neither a list nor a tuple."""

    def __init__(self, *items):
        self.items = items

    def __repr__(self):
        return f"Sequence{self.items}"

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def helpers_for(np):
    """Functions and classes that code can use without defining them."""
    if np.__name__ in _HELPERS:
        return _HELPERS[np.__name__]

    def unaligned(array):
        """A copy whose elements start at an odd address."""
        array = np.asarray(array)
        if array.dtype.hasobject:
            # Objects cannot be in memory from elsewhere, but in a field at any place.
            copy = np.zeros(array.shape, [("pad", "u1"), ("data", array.dtype)])["data"]
        else:
            memory = np.zeros(array.nbytes + 1, np.uint8)[1:]
            copy = np.ndarray(array.shape, array.dtype, memory.data)
        copy[...] = array
        return copy

    def readonly(array):
        """A view that cannot be written to."""
        view = array.view()
        view.flags.writeable = False
        return view

    class Subclass(np.ndarray):
        """An array that knows what it was made from."""

        def __array_finalize__(self, origin):
            self.origin = type(origin).__name__

    class ArrayLike:
        """An object that is no array, but offers one in one of the ways that NumPy knows."""

        def __init__(self, array, protocol="__array__"):
            self.array = np.array(array)
            self.protocol = protocol

        def __repr__(self):
            return f"ArrayLike({self.array!r})"

        def __getattr__(self, name):
            if name != self.__dict__.get("protocol"):
                raise AttributeError(name)
            return getattr(self.array, name)

    def attempt(function, *arguments, **keywords):
        """The result of a call, or a text about the exception that it raises."""
        try:
            return function(*arguments, **keywords)
        except Exception as e:
            return clean(f"{type(e).__name__}: {e}")

    # The type of the numbers for which NumPy's tests define a dtype.
    rational = importlib.import_module(f"{np.__name__}._core._rational_tests").rational

    helpers = [unaligned, readonly, path, Index, Number, Sequence, ArrayLike, Subclass, attempt, rational]
    _HELPERS[np.__name__] = {helper.__name__: helper for helper in helpers}
    return _HELPERS[np.__name__]


_HELPERS = {}

# The folder for files that code makes. Both packages must see the same names.
FOLDER = Path(tempfile.gettempdir()) / f"compare-{os.getpid()}"
atexit.register(shutil.rmtree, FOLDER, ignore_errors=True)


def empty_folder():
    """Removes the files of other code. The folder is the current one, for names without a path."""
    shutil.rmtree(FOLDER, ignore_errors=True)
    FOLDER.mkdir()
    os.chdir(FOLDER)


def path(content=None, suffix=""):
    """The name of a file for this piece of code. It exists only if it has a content."""
    name = FOLDER / f"file{len(list(FOLDER.iterdir()))}{suffix}"
    if content is not None:
        name.write_bytes(gzip.compress(content) if suffix == ".gz" else content)
    return str(name)


def clean(text):
    """Removes what must differ from a message: the package's name and folder, and addresses."""
    if isinstance(text, bytes | bytearray):
        text = text.replace(b"rustynumpy", b"numpy")
        return re.sub(rb"\b0x[0-9a-fA-F]{6,}", b"0x...", text)
    text = text.replace("rustynumpy", "numpy")
    text = re.sub(r"""(?<=["'])/[\w./-]*/(?=numpy/)""", "", text)
    return re.sub(r"\b0x[0-9a-fA-F]{6,}", "0x...", text)


# Comparing results -----------------------------------------------------------


class Comparison:
    """Finds the first difference between two results. Its methods return it as text, or None."""

    def __init__(self, numpy, port, ulps=0, close=0):
        self.numpy = numpy
        self.port = port
        self.ulps = ulps
        self.close = close

    def outcomes(self, x, y):
        if x.error is not None or y.error is not None:
            difference = self.errors(x.error, y.error)
        else:
            difference = self.values(x.value, y.value, "the result")
        if difference is None:
            difference = self.values(x.variables, y.variables, "the variables")
        if difference is None and x.warnings != y.warnings:
            difference = f"warnings: {show(y.warnings, 1000)} instead of {show(x.warnings, 1000)}"
        if difference is None and x.output != y.output:
            difference = f"output: {show(y.output)} instead of {show(x.output)}"
        return difference

    def errors(self, x, y):
        if x is None:
            return f"error: {type(y).__name__}: {clean(str(y))}, but NumPy has a result"
        if y is None:
            return f"error: none instead of {type(x).__name__}: {clean(str(x))}"
        if type(x).__name__ != type(y).__name__:
            return (
                f"error: {type(y).__name__}: {clean(str(y))} instead of "
                f"{type(x).__name__}: {clean(str(x))}"
            )
        if clean(str(x)) != clean(str(y)):
            return f"message: {type(x).__name__}: {clean(str(y))!r} instead of {clean(str(x))!r}"
        return None

    def values(self, x, y, path):
        # Classes that code makes with `type` can have no module.
        modules = [getattr(type(v), "__module__", None) for v in (x, y)]
        names = [clean(f"{m}.{type(v).__qualname__}") for m, v in zip(modules, (x, y))]
        if names[0] != names[1]:
            # `attempt` returns the text of an exception.
            texts = [f" {show(v)}" if isinstance(v, str) else "" for v in (x, y)]
            return f"type: {path} is a {names[1]}{texts[1]} instead of a {names[0]}{texts[0]}"
        if path.count("[") > NESTING:
            return None
        if isinstance(x, self.numpy.ndarray):
            return self.arrays(x, y, path)
        if isinstance(x, self.numpy.generic):
            return self.scalars(x, y, path)
        if isinstance(x, self.numpy.dtype):
            return self.dtypes(x, y, path)
        if isinstance(x, float):
            return self.floats(self.numpy.array(x), self.numpy.array(y), path)
        if isinstance(x, complex):
            return self.floats(self.numpy.array(x), self.numpy.array(y), path)
        if isinstance(x, dict):
            if [clean(str(k)) for k in x] != [clean(str(k)) for k in y]:
                return f"keys: {path} has {show(list(y))} instead of {show(list(x))}"
            pairs = ((f"{path}[{k!r}]" if path != "the variables" else k, v, w)
                     for (k, v), w in zip(x.items(), y.values()))
            return self.first(pairs)
        if isinstance(x, (list, tuple)):
            if len(x) != len(y):
                return f"length: {path} has {len(y)} items instead of {len(x)}"
            return self.first((f"{path}[{i}]", v, w) for i, (v, w) in enumerate(zip(x, y)))
        if isinstance(x, (str, bytes, bytearray)):
            # Pickles have the names of modules in them.
            x, y = clean(x), clean(y)
        if isinstance(x, (int, str, bytes, bytearray, range, type(None))):
            if x != y:
                return f"value: {path} is {show(y)} instead of {show(x)}"
            return None
        if isinstance(x, slice):
            return self.first(
                (f"{path}.{name}", getattr(x, name), getattr(y, name))
                for name in ("start", "stop", "step")
            )
        if isinstance(x, (set, frozenset)):
            x, y = (sorted(map(representation, v)) for v in (x, y))
            return None if x == y else f"value: {path} is {show(y)} instead of {show(x)}"
        if isinstance(x, memoryview):
            return self.first(
                (f"{path}.{name}", getattr(x, name), getattr(y, name))
                for name in ("format", "itemsize", "shape", "strides", "readonly", "nbytes")
            ) or self.bytes(x, y, path)
        if isinstance(x, types.ModuleType):
            return self.values(x.__name__, y.__name__, f"{path}.__name__")
        if isinstance(x, self.numpy.random.BitGenerator):
            return self.values(x.state, y.state, f"{path}.state")
        if isinstance(x, self.numpy.random.Generator):
            return self.values(x.bit_generator, y.bit_generator, f"{path}.bit_generator")
        if isinstance(x, self.numpy.random.RandomState):
            states = [v.get_state(legacy=False) for v in (x, y)]
            return self.values(*states, f"{path}.get_state(legacy=False)")
        if names[0].startswith("numpy") and hasattr(x, "__dict__"):
            return self.values(dict(vars(x)), dict(vars(y)), f"vars({path})")
        if representation(x) != representation(y):
            return f"value: {path} is {show(y)} instead of {show(x)}"
        return None

    def bytes(self, x, y, path):
        """Compares what two buffers contain. Those of objects have their addresses."""
        if "O" in x.format or x.tobytes() == y.tobytes():
            return None
        return f"value: other bytes in {path}"

    def first(self, triples):
        for path, x, y in triples:
            difference = self.values(x, y, path)
            if difference:
                return difference
        return None

    def dtypes(self, x, y, path):
        for name in ("char", "num", "itemsize", "alignment", "flags", "hasobject", "isnative"):
            # Types that others add are numbered in the order in which they come.
            if name != "num" or x.num < 256:
                v, w = getattr(x, name), getattr(y, name)
                if v != w:
                    return f"dtype: {path}.{name} is {w!r} instead of {v!r} ({show(y)}, {show(x)})"
        if representation(x) != representation(y):
            return f"dtype: {path} is {show(y)} instead of {show(x)}"
        if x.names is not None:
            for name in x.names:
                difference = self.dtypes(x[name], y[name], f"{path}[{name!r}]")
                if difference:
                    return difference
        return self.values(*map(metadata, (x, y)), f"{path}.metadata")

    def scalars(self, x, y, path):
        difference = self.dtypes(x.dtype, y.dtype, f"{path}.dtype")
        return difference or self.elements(self.numpy.asarray(x), self.port.asarray(y), path)

    def arrays(self, x, y, path):
        difference = self.dtypes(x.dtype, y.dtype, f"{path}.dtype")
        if difference:
            return difference
        if x.shape != y.shape:
            return f"shape: that of {path} is {y.shape} instead of {x.shape}"
        if x.size > 0:
            # The strides of dimensions of length 1 do not matter.
            strides = [tuple(s if n > 1 else 0 for s, n in zip(v.strides, v.shape)) for v in (x, y)]
            if strides[0] != strides[1]:
                return f"strides: those of {path} are {y.strides} instead of {x.strides}"
        if x.flags.num != y.flags.num:
            return f"flags: those of {path} are {flags(y)} instead of {flags(x)} ({y.flags.num:#x}, {x.flags.num:#x})"
        if owner(x) != owner(y):
            return f"base: the memory of {path} belongs to {owner(y)} instead of {owner(x)}"
        # Once is enough for elements that are repeated by broadcasting.
        once = tuple(slice(0, 1) if step == 0 else slice(None) for step in x.strides)
        plain = x.view(self.numpy.ndarray), y.view(self.port.ndarray)
        difference = self.elements(*(v[*once, ...] for v in plain), path)
        if difference is None and getattr(x, "__dict__", None):
            difference = self.values(dict(vars(x)), dict(vars(y)), f"vars({path})")
        return difference

    def elements(self, x, y, path):
        """Compares two arrays of the same shape and dtype."""
        if x.dtype.names is not None:
            if x.ndim > 32:  # leaves room for the dimensions of the fields
                x, y = x.ravel(), y.ravel()
            for name in x.dtype.names:
                difference = self.elements(x[name], y[name], f"{path}[{name!r}]")
                if difference:
                    return difference
            return None
        if x.dtype.char in "OT":
            return self.first(
                (f"{path}[{index(i, x.shape)}]", v, w)
                for i, (v, w) in enumerate(zip(x.ravel().tolist(), y.ravel().tolist()))
            )
        memory = [v.tobytes() for v in (x, y)]
        if memory[0] == memory[1]:
            return None
        if x.dtype.kind in "SU" and b"0x" in memory[0].replace(b"\0", b""):
            # The text of objects can contain their addresses.
            return self.values(x.tolist(), y.tolist(), path)
        if len(memory[0]) != len(memory[1]):
            return f"value: {path} has {len(memory[1])} bytes instead of {len(memory[0])}"
        x, y = (self.numpy.frombuffer(m, x.dtype).reshape(x.shape) for m in memory)
        if x.dtype.kind in "fc":
            return self.floats(x, y, path)
        n = x.itemsize
        pairs = ([m[i * n : i * n + n] for m in memory] for i in range(x.size))
        wrong = [i for i, (v, w) in zip(self.numpy.ndindex(x.shape), pairs) if v != w]
        return self.wrong(x, y, wrong, path)

    def floats(self, x, y, path):
        """Compares two arrays of NumPy. All kinds of NaN are the same."""
        numpy = self.numpy
        shape = x.shape
        if x.dtype.kind == "c":
            part = x.real.dtype
            x, y = (v.astype(v.dtype.newbyteorder("=")).ravel().view(part.newbyteorder("=")) for v in (x, y))
            x, y = (v.reshape(*shape, 2) for v in (x, y))
        else:
            x, y = (v.astype(v.dtype.newbyteorder("=")) for v in (x, y))
        with numpy.errstate(all="ignore"):
            same = (x == y) & (numpy.signbit(x) == numpy.signbit(y))
            same |= numpy.isnan(x) & numpy.isnan(y)
            if self.ulps:
                same |= numpy.abs(x - y) <= self.ulps * numpy.spacing(numpy.maximum(abs(x), abs(y)))
            if self.close:
                largest = abs(x[numpy.isfinite(x)]).max(initial=1)
                same |= abs(x - y) <= max(self.close, 8 * numpy.finfo(x.dtype).eps) * largest
        wrong = [tuple(int(n) for n in i) for i in numpy.argwhere(~same)]
        return self.wrong(x, y, wrong, path)

    def wrong(self, x, y, wrong, path):
        if not wrong:
            return None
        i = wrong[0]
        more = f" ({len(wrong)} of {x.size} differ)" if x.size > 1 else ""
        where = f"[{', '.join(map(str, i))}]" if i else ""
        return f"value: {path}{where} is {element(y, i)} instead of {element(x, i)}{more}"


def element(array, i):
    """An element as text. Some are garbage that the package cannot show."""
    try:
        repr(array[i])
    except Exception:
        return show(array[(*i, ...)].tobytes())
    return show(array[i])


def metadata(dtype):
    """The metadata of a dtype, which NumPy lets be something else than a dictionary."""
    try:
        return None if dtype.metadata is None else dict(dtype.metadata)
    except (TypeError, ValueError, AttributeError) as e:
        return str(e)


def index(i, shape):
    """The indices of the element with a number in C order."""
    result = []
    for n in reversed(shape):
        result.append(i % n)
        i //= n
    return ", ".join(map(str, reversed(result)))


FLAGS = {
    "C_CONTIGUOUS": 0x1, "F_CONTIGUOUS": 0x2, "OWNDATA": 0x4, "ALIGNED": 0x100, "WRITEABLE": 0x400, "WRITEBACKIFCOPY": 0x2000,
    "WARN_ON_WRITE": 0x80000000,
}  # fmt: skip


def flags(array):
    # `array.flags["WRITEABLE"]` can give a warning.
    return " ".join(name for name, bit in FLAGS.items() if array.flags.num & bit) or "none"


def owner(array):
    """What keeps the memory of an array alive."""
    base = array.base
    name = clean(f"{type(base).__module__}.{type(base).__qualname__}")
    try:
        return f"{name} of shape {base.shape}"
    except (AttributeError, ValueError):
        # Iterators only have a shape until they are at the end.
        return name


def representation(value):
    """What ``repr`` returns or raises. Some dates have no text, for example."""
    try:
        return clean(repr(value))
    except Exception as e:
        return f"a {type(value).__name__} ({type(e).__name__}: {clean(str(e))})"


def show(value, limit=300):
    text = representation(value)
    return text if len(text) <= limit else text[:limit] + "..."


def load(name):
    """Imports a package and those of its modules that it does not import itself."""
    package = importlib.import_module(name)
    modules = ["lib.introspect", "lib.recfunctions", "lib.user_array", "testing.overrides"]
    for module in [*modules, "_core._umath_tests"]:
        importlib.import_module(f"{name}.{module}")
    return package


class Packages:
    """Both packages, and what to do with code.

    `note` is told which code runs with which package, and `by_chance` about code for which
    NumPy does not always have the same result.
    """

    def __init__(self, note=lambda text, who: None, by_chance=lambda text: None):
        self.numpy, self.port = load("numpy"), load("rustynumpy")
        self.note = note
        self.by_chance = by_chance
        sys.path.insert(0, str(HERE))
        self.known = importlib.import_module("known")
        self.garbage = importlib.import_module("garbage").Garbage(self.numpy)

    def difference(self, text):
        """Returns the difference that some code makes, or None."""
        code = Code(text)
        self.note(text, "N")
        x = code.run(self.numpy)
        self.note(text, "R")
        y = code.run(self.port)
        self.note(text, "C")
        difference = Comparison(self.numpy, self.port, **code.tolerance).outcomes(x, y)
        if difference is None or self.known.reason(text, difference):
            return None
        if self.depends_on_chance(code, x):
            self.by_chance(text)
            return None
        return difference

    def depends_on_chance(self, code, outcome):
        """Whether NumPy has another result when there is something else in unused memory."""
        comparison = Comparison(self.numpy, self.numpy, **code.tolerance)
        # Most bytes make numbers so large that other dtypes have no room for them, and all but
        # zeros are true.
        for byte in (0xFF, 0, random.randrange(1, 0xFF)):
            self.note(code.text, "N")
            again = code.run(self.numpy, lambda: self.garbage.use(byte))
            self.garbage.end()
            self.note(code.text, "C")
            if comparison.outcomes(outcome, again) is not None:
                return True
        return False


# Making code smaller ---------------------------------------------------------


def kind_of(difference):
    """What differences with the same reason have in common, more or less."""
    text = re.sub(r"'[^']*'|\"[^\"]*\"", "'...'", difference)
    text = re.sub(r"[-+]?\d[\d.e+-]*j?", "#", text)
    return re.sub(r"\((#,? ?)+\)|\[(#,? ?)+\]", "#", text)[:200]


def shrink(text, difference, packages, trials=3000):
    """Returns shorter code with the same kind of difference, and that difference."""
    kind = kind_of(difference)
    comment = TOLERANCE.search(text)
    comment = f"  {comment[0]}" if comment else ""
    progress = True
    while progress and trials > 0:
        progress = False
        for candidate in smaller(ast.parse(text)):
            candidate += comment
            if len(candidate) >= len(text):
                continue
            trials -= 1
            if trials <= 0:
                break
            try:
                found = packages.difference(candidate)
            except Exception:
                continue
            if found and kind_of(found) == kind:
                text, difference, progress = candidate, found, True
                break
    return text, difference


def smaller(tree):
    """Yields the source of variants of a syntax tree with something left out."""
    for parent in list(ast.walk(tree)):
        for field, value in ast.iter_fields(parent):
            if isinstance(value, list):
                for i in range(len(value)):
                    if isinstance(value[i], (ast.expr, ast.keyword, ast.stmt)):
                        yield from variant(tree, value, slice(i, i + 1), [])
                    if isinstance(value[i], ast.expr):
                        for child in parts(value[i]):
                            yield from variant(tree, value, slice(i, i + 1), [child])
            elif isinstance(value, ast.expr):
                for child in parts(value):
                    setattr(parent, field, child)
                    yield from source(tree)
                    setattr(parent, field, value)


def variant(tree, items, where, replacement):
    old = items[where]
    items[where] = replacement
    yield from source(tree)
    items[where.start : where.start + len(replacement)] = old


def source(tree):
    try:
        yield ast.unparse(tree)
    except Exception:
        pass


# A shorter one would often be another dtype: 'f' for 'f2'.
DTYPE = re.compile(r"[<>=|]?[a-zA-Z]\d+(\[\w+\])?")


def parts(node):
    """Expressions that can take the place of another one."""
    if isinstance(node, ast.Constant):
        value = node.value
        if isinstance(value, str) and DTYPE.fullmatch(value):
            return
        if isinstance(value, (str, bytes)) and len(value) > 1:
            yield ast.Constant(value[: len(value) // 2])
            yield ast.Constant(value[1:])
        elif type(value) is int and value not in (0, 1):
            yield from map(ast.Constant, (0, 1, value // 2))
        elif type(value) is float and value not in (0.0, 1.0):
            yield from map(ast.Constant, (0.0, 1.0))
        return
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if not (isinstance(node.func.value, ast.Name) and node.func.value.id == "np"):
            yield node.func.value
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.keyword):
            child = child.value
        if isinstance(child, ast.expr) and not isinstance(child, ast.Name | ast.Slice):
            yield child


# Fuzzing ---------------------------------------------------------------------


class Note:
    """A file in memory that says what a worker does, for when it dies."""

    SIZE = 1 << 16

    def __init__(self, path):
        with open(path, "r+b") as file:
            self.memory = mmap.mmap(file.fileno(), self.SIZE)
        self.count = 0

    def write(self, text, who):
        self.count += 1
        data = text.encode()[: self.SIZE - 16]
        self.memory[0:16] = struct.pack("<QIc3x", self.count, len(data), who.encode())
        self.memory[16 : 16 + len(data)] = data

    def read(self):
        count, length, who = struct.unpack("<QIc3x", self.memory[0:16])
        return count, who.decode(), self.memory[16 : 16 + length].decode(errors="replace")


def work(options):
    """Compares code from an area until the time is over, and writes what it finds as JSON."""
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY, MEMORY))
    faulthandler.enable()
    # LAPACK prints messages about wrong arguments to the standard output.
    messages = os.fdopen(os.dup(1), "w")
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
    by_chance = set()

    def report_chance(text):
        kind = tuple(called(text))
        if kind not in by_chance:
            by_chance.add(kind)
            what = "a result that depends on chance"
            print(json.dumps({"code": text, "stock": what}), file=messages, flush=True)

    packages = Packages(Note(options.note).write, report_chance)
    area, _, function = options.area.partition(".")
    case = getattr(importlib.import_module(f"areas.{area}"), function or "case")
    rng = random.Random(options.seed)
    seen = set()
    end = time.monotonic() + options.seconds
    count = 0
    while time.monotonic() < end:
        text = case(rng)
        count += 1
        try:
            difference = packages.difference(text)
        except Exception as e:
            difference = f"no comparison: {type(e).__name__}: {e}"
        if difference is None:
            continue
        kind = (kind_of(difference), *called(text))
        if kind not in seen:
            seen.add(kind)
            shorter, difference = shrink(text, difference, packages)
            message = {"code": shorter, "difference": difference, "original": text}
            print(json.dumps(message), file=messages, flush=True)
    print(json.dumps({"count": count}), file=messages, flush=True)


def called(text):
    """The function that some code is probably about."""
    names = re.findall(r"\bnp\.([\w.]+)\(|\)\.(\w+)\(|\b\w+\.(\w+)\(", text.splitlines()[-1])
    return [next(filter(None, name)) for name in names[:1]]


class Report:
    """Collects what the workers of all jobs find."""

    def __init__(self):
        self.lock = threading.Lock()
        self.found = {}
        self.stock = {}
        self.count = 0

    def add(self, code, difference, original=None):
        kind = (kind_of(difference), *called(code))
        with self.lock:
            old = self.found.get(kind)
            if old is None or len(code) < len(old[0]):
                self.found[kind] = (code, difference, original)

    def add_stock(self, code, what):
        """Adds something that is wrong with NumPy itself."""
        kind = (what, *called(code))
        with self.lock:
            old = self.stock.get(kind)
            if old is None or len(code) < len(old):
                self.stock[kind] = code


def supervise(options, seed, report):
    """Runs one worker after the other until the time is over: a new one after each crash."""
    end = time.monotonic() + options.seconds
    while (left := end - time.monotonic()) > 1:
        # The files of a worker that dies go away with this folder.
        with tempfile.TemporaryDirectory() as folder:
            note_path = os.path.join(folder, "note")
            with open(note_path, "wb") as file:
                file.truncate(Note.SIZE)
            command = [sys.executable, __file__, "work", options.area]
            command += ["--seed", str(seed), "--seconds", str(left), "--note", note_path]
            seed += 1
            worker = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env={**os.environ, "TMPDIR": folder},
            )
            note = Note(note_path)
            hung = threading.Event()
            watcher = threading.Thread(target=watch, args=(worker, note, hung), daemon=True)
            watcher.start()
            errors = []
            reader = threading.Thread(target=lambda: errors.extend(worker.stderr), daemon=True)
            reader.start()
            for line in worker.stdout:
                message = json.loads(line)
                if "stock" in message:
                    report.add_stock(message["code"], message["stock"])
                elif "code" in message:
                    report.add(**message)
                else:
                    with report.lock:
                        report.count += message["count"]
            status = worker.wait()
            reader.join(5)
            if status == 0:
                continue
            count, who, text = note.read()
            if status > 0 or not text:
                sys.stderr.write("".join(errors[-30:]))
                raise SystemExit(f"a worker failed with status {status} outside of the code")
            what = "an endless loop" if hung.is_set() else f"a crash ({name_of(status)})"
            with report.lock:
                report.count += count // 3
            if who == "N":
                report.add_stock(text, what)
            elif who == "C":
                # NumPy has views of memory that is not there any more.
                report.add_stock(text, f"{what} when the result is compared")
            else:
                report.add(text, f"crash: {what}")


def watch(worker, note, hung):
    """Kills a worker that does the same for too long."""
    last, since = None, time.monotonic()
    while worker.poll() is None:
        time.sleep(1)
        count = note.read()[0]
        if count != last:
            last, since = count, time.monotonic()
        # Loading the packages takes a while.
        elif count and time.monotonic() - since > PATIENCE:
            hung.set()
            worker.kill()


def name_of(status):
    try:
        return signal.Signals(-status).name
    except ValueError:
        return f"status {status}"


def fuzz(options):
    report = Report()
    seed = options.seed if options.seed is not None else random.randrange(1 << 30)
    jobs = [
        threading.Thread(target=supervise, args=(options, seed + (i << 32), report), daemon=True)
        for i in range(options.jobs)
    ]
    for job in jobs:
        job.start()
    for job in jobs:
        job.join()
    print(
        f"{options.area}: {report.count} pieces of code, {len(report.found)} kinds of "
        f"differences (seed {seed})"
    )
    for (what, *_), text in list(report.stock.items())[: options.limit]:
        print(f"\nNumPy itself has {what}:\n    {indented(text)}")
    for text, difference, original in list(report.found.values())[: options.limit]:
        print(f"\n{difference}\n    {indented(text)}")
        if options.verbose and original:
            print(f"found with\n    {indented(original)}")
    if len(report.found) > options.limit:
        print(f"\n... and {len(report.found) - options.limit} more kinds (--limit)")
    return 1 if report.found else 0


def indented(text):
    return text.replace("\n", "\n    ")


# Commands --------------------------------------------------------------------


def show_code(options):
    by_chance = []
    packages = Packages(by_chance=by_chance.append)
    text = options.code if options.code != "-" else sys.stdin.read()
    code = Code(text)
    for name, np in [("NumPy", packages.numpy), ("rustynumpy", packages.port)]:
        outcome = code.run(np)
        print(f"{name}:")
        for title, value in outcome._asdict().items():
            if title == "error" and value is not None:
                print(f"    error: {type(value).__name__}: {value}")
            elif title in ("value", "variables") or value:
                print(f"    {title}: {indented(repr(value))}")
    difference = packages.difference(text)
    chance = "NumPy's result depends on chance" if by_chance else "no difference"
    print(difference or chance)
    return 1 if difference else 0


def run_cases(options):
    packages = Packages()
    count = failed = 0
    for path in sorted((HERE / "cases").glob("*.py")):
        if options.names and path.stem not in options.names:
            continue
        module = importlib.import_module(f"cases.{path.stem}")
        for text in module.CASES:
            count += 1
            difference = packages.difference(text)
            if difference:
                failed += 1
                print(f"{path.stem}: {difference}\n    {indented(text)}")
        for text, expected in getattr(module, "CRASHES", {}).items():
            count += 1
            outcome = Code(text).run(packages.port)
            error = outcome.error
            result = repr(outcome.value) if error is None else f"{type(error).__name__}: {error}"
            if not result.startswith(expected):
                failed += 1
                print(f"{path.stem}: {result} instead of {expected}\n    {indented(text)}")
    print(f"{count} cases, {failed} make a difference")
    return 1 if failed else 0


def main():
    if not ENVIRONMENT.keys() <= os.environ.keys():
        environment = {**ENVIRONMENT, **os.environ}
        os.execve(sys.executable, [sys.executable, *sys.argv], environment)
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(required=True, metavar="COMMAND")

    command = commands.add_parser("code", help="show what both packages do with some code")
    command.add_argument("code", help="the code, or - for the standard input")
    command.set_defaults(run=show_code)

    command = commands.add_parser("cases", help="check the code that once made a difference")
    command.add_argument("names", nargs="*", help="files in cases/, without .py (default: all)")
    command.set_defaults(run=run_cases)

    command = commands.add_parser("fuzz", help="check random code")
    command.add_argument("area", help="the name of a file in areas/, without .py")
    command.add_argument("--seconds", type=float, default=60, help="default: %(default)s")
    command.add_argument("--seed", type=int, help="default: a random one")
    command.add_argument("-j", "--jobs", type=int, default=2, help="default: %(default)s")
    command.add_argument("--limit", type=int, default=40, help="show at most so many kinds")
    command.add_argument("-v", "--verbose", action="store_true", help="show also the code before it was shortened")
    command.set_defaults(run=fuzz)

    command = commands.add_parser("work")
    command.add_argument("area")
    command.add_argument("--seconds", type=float)
    command.add_argument("--seed", type=int)
    command.add_argument("--note")
    command.set_defaults(run=work)

    options = parser.parse_args()
    sys.exit(options.run(options))


if __name__ == "__main__":
    main()
