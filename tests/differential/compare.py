#!/usr/bin/env python3
"""Runs the same code with NumPy and with rustynumpy, and compares what happens.

    python tools/dev.py python tests/differential/compare.py code 'np.arange(6).reshape(2, 3).sum(axis=1)'
    python tools/dev.py python tests/differential/compare.py cases
    python tools/dev.py python tests/differential/compare.py fuzz ufuncs --seconds 60

Code is what one would type into a cell of a notebook. Both packages run it in a
namespace of their own, in which ``np`` is the package. They must agree about

* the value of the last line, if that is an expression, and the variables: the type,
  dtype, shape, strides, flags and elements of arrays, and all this inside of containers;
* the exception and its message, the warnings, and what the code prints.

``code`` shows both results. ``cases`` runs the code in ``cases/*.py``, which is there
because it once made a difference. ``fuzz`` makes up code: ``areas/NAME.py`` has a
function ``case(rng)`` that returns some. It reports each kind of difference once, with
the smallest code that shows it. Crashes and endless loops count as differences.

A comment ``# ulps: 4`` in the code allows this distance between floating-point numbers.
Differences that are intended are in ``known.py``.
"""

import argparse
import ast
import collections
import contextlib
import contextvars
import faulthandler
import importlib
import io
import json
import mmap
import os
import random
import re
import resource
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

# With AVX-512, NumPy calculates many functions with a library of Intel, whose results
# differ in the last bits. Without it both use the same algorithms.
os.environ.setdefault("NPY_DISABLE_CPU_FEATURES", "X86_V4 AVX512_ICL AVX512_SPR")
# Threads do not help with small arrays.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

# The seconds after which a piece of code counts as an endless loop, and the memory that
# a process may use.
PATIENCE = 15
MEMORY = 4 << 30


# Running code ----------------------------------------------------------------

Outcome = collections.namedtuple("Outcome", "value variables error warnings output")


class Code:
    """Some statements and maybe an expression, compiled once for both packages."""

    def __init__(self, text):
        self.text = text
        tree = ast.parse(text)
        self.expression = None
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            last = ast.Expression(tree.body.pop().value)
            self.expression = compile(last, "<code>", "eval")
        self.statements = compile(tree, "<code>", "exec") if tree.body else None
        found = re.search(r"# ulps: (\d+)", text)
        self.ulps = int(found[1]) if found else 0

    def run(self, np):
        # The settings of NumPy are context variables, so they end with the code.
        return contextvars.Context().run(self._run, np)

    def _run(self, np):
        if "random" in self.text:
            np.random.seed(12345)
        helpers = helpers_for(np)
        namespace = {"np": np, **helpers}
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
            if not (k.startswith("__") or k in helpers or isinstance(v, types.ModuleType))
        }
        messages = [(w.category.__name__, clean(str(w.message))) for w in caught]
        return Outcome(value, variables, error, messages, clean(output.getvalue()))


def helpers_for(np):
    """Functions that code can use without defining them."""
    if np.__name__ in _HELPERS:
        return _HELPERS[np.__name__]

    def unaligned(array):
        """A copy whose elements start at an odd address."""
        array = np.asarray(array)
        memory = np.zeros(array.nbytes + 1, np.uint8)[1:]
        copy = np.ndarray(array.shape, array.dtype, memory.data)
        copy[...] = array
        return copy

    def readonly(array):
        """A view that cannot be written to."""
        view = array.view()
        view.flags.writeable = False
        return view

    _HELPERS[np.__name__] = {"unaligned": unaligned, "readonly": readonly}
    return _HELPERS[np.__name__]


_HELPERS = {}


def clean(text):
    """Removes what must differ from a message: the name of the package and addresses."""
    text = text.replace("rustynumpy", "numpy")
    return re.sub(r"\b0x[0-9a-f]{6,}", "0x...", text)


# Comparing results -----------------------------------------------------------


class Comparison:
    """Finds the first difference between two results. Its methods return it as text, or None."""

    def __init__(self, numpy, port, ulps=0):
        self.numpy = numpy
        self.port = port
        self.ulps = ulps

    def outcomes(self, x, y):
        if x.error is not None or y.error is not None:
            difference = self.errors(x.error, y.error)
        else:
            difference = self.values(x.value, y.value, "the result")
        if difference is None:
            difference = self.values(x.variables, y.variables, "the variables")
        if difference is None and x.warnings != y.warnings:
            difference = f"warnings: {show(y.warnings)} instead of {show(x.warnings)}"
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
        names = [clean(f"{type(v).__module__}.{type(v).__qualname__}") for v in (x, y)]
        if names[0] != names[1]:
            return f"type: {path} is a {names[1]} instead of a {names[0]}"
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
        if isinstance(x, (int, str, bytes, bytearray, slice, range, type(None))):
            if x != y:
                return f"value: {path} is {show(y)} instead of {show(x)}"
            return None
        if isinstance(x, (set, frozenset)):
            x, y = (sorted(map(clean, map(repr, v))) for v in (x, y))
            return None if x == y else f"value: {path} is {show(y)} instead of {show(x)}"
        if isinstance(x, memoryview):
            return self.first(
                (f"{path}.{name}", getattr(x, name), getattr(y, name))
                for name in ("format", "itemsize", "shape", "strides", "readonly", "nbytes")
            ) or (None if x.tobytes() == y.tobytes() else f"value: other bytes in {path}")
        if isinstance(x, self.numpy.random.BitGenerator):
            return self.values(x.state, y.state, f"{path}.state")
        if isinstance(x, self.numpy.random.Generator):
            return self.values(x.bit_generator, y.bit_generator, f"{path}.bit_generator")
        if isinstance(x, self.numpy.random.RandomState):
            return self.values(x.get_state(), y.get_state(), f"{path}.get_state()")
        if type(x).__module__.startswith("numpy") and hasattr(x, "__dict__"):
            return self.values(dict(vars(x)), dict(vars(y)), f"vars({path})")
        if clean(repr(x)) != clean(repr(y)):
            return f"value: {path} is {show(y)} instead of {show(x)}"
        return None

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
        if clean(repr(x)) != clean(repr(y)):
            return f"dtype: {path} is {show(y)} instead of {show(x)}"
        if x.names is not None:
            for name in x.names:
                difference = self.dtypes(x[name], y[name], f"{path}[{name!r}]")
                if difference:
                    return difference
        metadata = [dict(v.metadata) if v.metadata is not None else None for v in (x, y)]
        return self.values(*metadata, f"{path}.metadata")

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
            return f"flags: those of {path} are {flags(y)} instead of {flags(x)}"
        difference = self.elements(x.view(self.numpy.ndarray), y.view(self.port.ndarray), path)
        if difference is None and getattr(x, "__dict__", None):
            difference = self.values(dict(vars(x)), dict(vars(y)), f"vars({path})")
        return difference

    def elements(self, x, y, path):
        """Compares two arrays of the same shape and dtype."""
        if x.dtype.names is not None:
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
        if len(memory[0]) != len(memory[1]):
            return f"value: {path} has {len(memory[1])} bytes instead of {len(memory[0])}"
        x, y = (self.numpy.frombuffer(m, x.dtype).reshape(x.shape) for m in memory)
        if x.dtype.kind in "fc":
            return self.floats(x, y, path)
        wrong = [i for i in self.numpy.ndindex(x.shape) if x[i].tobytes() != y[i].tobytes()]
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
        wrong = [tuple(int(n) for n in i) for i in numpy.argwhere(~same)]
        return self.wrong(x, y, wrong, path)

    def wrong(self, x, y, wrong, path):
        if not wrong:
            return None
        i = wrong[0]
        more = f" ({len(wrong)} of {x.size} differ)" if x.size > 1 else ""
        where = f"[{', '.join(map(str, i))}]" if i else ""
        return f"value: {path}{where} is {y[i]!r} instead of {x[i]!r}{more}"


def index(i, shape):
    """The indices of the element with a number in C order."""
    result = []
    for n in reversed(shape):
        result.append(i % n)
        i //= n
    return ", ".join(map(str, reversed(result)))


def flags(array):
    names = ["C_CONTIGUOUS", "F_CONTIGUOUS", "OWNDATA", "WRITEABLE", "ALIGNED", "WRITEBACKIFCOPY"]
    return " ".join(name for name in names if array.flags[name]) or "none"


def show(value, limit=300):
    text = clean(repr(value))
    return text if len(text) <= limit else text[:limit] + "..."


class Packages:
    """Both packages, and what to do with code."""

    def __init__(self, note=lambda text, who: None):
        self.numpy = importlib.import_module("numpy")
        self.port = importlib.import_module("rustynumpy")
        self.note = note
        sys.path.insert(0, str(HERE))
        self.known = importlib.import_module("known")

    def difference(self, text):
        """Returns the difference that some code makes, or None."""
        code = Code(text)
        self.note(text, "N")
        x = code.run(self.numpy)
        self.note(text, "R")
        y = code.run(self.port)
        self.note(text, "C")
        difference = Comparison(self.numpy, self.port, code.ulps).outcomes(x, y)
        if difference and self.known.reason(text, difference):
            return None
        return difference


# Making code smaller ---------------------------------------------------------


def kind_of(difference):
    """What differences with the same reason have in common, more or less."""
    text = re.sub(r"'[^']*'|\"[^\"]*\"", "'...'", difference)
    text = re.sub(r"[-+]?\d[\d.e+-]*j?", "#", text)
    return re.sub(r"\((#,? ?)+\)|\[(#,? ?)+\]", "#", text)[:200]


def shrink(text, difference, packages, trials=3000):
    """Returns shorter code with the same kind of difference, and that difference."""
    kind = kind_of(difference)
    comment = re.search(r"# ulps: \d+", text)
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


def parts(node):
    """Expressions that can take the place of another one."""
    if isinstance(node, ast.Constant):
        value = node.value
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
    packages = Packages(Note(options.note).write)
    area = importlib.import_module(f"areas.{options.area}")
    rng = random.Random(options.seed)
    seen = collections.Counter()
    end = time.monotonic() + options.seconds
    count = 0
    while time.monotonic() < end:
        text = area.case(rng)
        count += 1
        try:
            difference = packages.difference(text)
        except SyntaxError as e:
            difference = f"syntax: {e}"
        if difference is None:
            continue
        kind = (kind_of(difference), *called(text))
        seen[kind] += 1
        if seen[kind] == 1:
            text, difference = shrink(text, difference, packages)
            print(json.dumps({"code": text, "difference": difference}), flush=True)
    print(json.dumps({"count": count, "differences": seen.total()}), flush=True)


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
        self.differences = 0

    def add(self, code, difference):
        kind = (kind_of(difference), *called(code))
        with self.lock:
            old = self.found.get(kind)
            if old is None or len(code) < len(old[0]):
                self.found[kind] = (code, difference)


def supervise(options, seed, report):
    """Runs one worker after the other until the time is over: a new one after each crash."""
    end = time.monotonic() + options.seconds
    while (left := end - time.monotonic()) > 1:
        with tempfile.NamedTemporaryFile() as file:
            file.truncate(Note.SIZE)
            command = [sys.executable, __file__, "work", options.area]
            command += ["--seed", str(seed), "--seconds", str(left), "--note", file.name]
            seed += 1
            worker = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
            )
            note = Note(file.name)
            hung = threading.Event()
            watcher = threading.Thread(target=watch, args=(worker, note, hung), daemon=True)
            watcher.start()
            errors = []
            reader = threading.Thread(target=lambda: errors.extend(worker.stderr), daemon=True)
            reader.start()
            for line in worker.stdout:
                message = json.loads(line)
                if "code" in message:
                    report.add(message["code"], message["difference"])
                else:
                    with report.lock:
                        report.count += message["count"]
                        report.differences += message["differences"]
            status = worker.wait()
            reader.join(5)
            if status == 0:
                continue
            count, who, text = note.read()
            if who == "C" or not text:
                sys.stderr.write("".join(errors[-30:]))
                raise SystemExit(f"a worker failed with status {status} outside of the code")
            what = "an endless loop" if hung.is_set() else f"a crash ({name_of(status)})"
            with report.lock:
                report.count += count // 3
            if who == "N":
                with report.lock:
                    report.stock.setdefault((what, *called(text)), text)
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
        f"{options.area}: {report.count} pieces of code, {report.differences} made a "
        f"difference, of {len(report.found)} kinds (seed {seed})"
    )
    for (what, *_), text in list(report.stock.items())[: options.limit]:
        print(f"\nNumPy itself has {what}:\n    {indented(text)}")
    for text, difference in list(report.found.values())[: options.limit]:
        print(f"\n{difference}\n    {indented(text)}")
    if len(report.found) > options.limit:
        print(f"\n... and {len(report.found) - options.limit} more kinds (--limit)")
    return 1 if report.found else 0


def indented(text):
    return text.replace("\n", "\n    ")


# Commands --------------------------------------------------------------------


def show_code(options):
    packages = Packages()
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
    print(difference or "no difference")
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
    print(f"{count} cases, {failed} make a difference")
    return 1 if failed else 0


def main():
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
