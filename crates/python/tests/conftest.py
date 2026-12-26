"""Tests of the extension from Python.

    python -m pytest crates/python/tests

They run against `build/python/numpy`, which is made from the newest library if it does not
exist (`tools/python/assemble.py`), or against the assembled package on PYTHONPATH.
Expected values come from an official NumPy in another process: `real("np.arange(3).tolist()")`.
"""

import importlib
import importlib.machinery
import importlib.util
import inspect
import os
import pathlib
import pickle
import re
import subprocess
import sys
import tempfile
import textwrap
import types
import warnings

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[3]
TOOLS = ROOT / "tools/python"


# ----------------------------------------------------------------------------------------
# the package under test


def package():
    """Directory of the assembled package."""
    for entry in sys.path:
        found = pathlib.Path(entry or ".", "numpy").absolute()
        links = list(found.glob("_core/_multiarray_umath.*"))
        if links and "_rustynumpy" in links[0].resolve().name:
            return found
    return ROOT / "build/python/numpy"


def pytest_configure(config):
    out = package()
    if not hasattr(config, "workerinput") and not out.is_dir():
        subprocess.run([sys.executable, TOOLS / "assemble.py", "--out", out], check=True)
    if str(out.parent) not in sys.path:
        sys.path.insert(0, str(out.parent))


def library():
    """The library behind the package."""
    return next(package().glob("_core/_multiarray_umath.*")).resolve()


def load(name, path=None):
    """Load a module from the library, as `import` does, but without the packages around it."""
    loader = importlib.machinery.ExtensionFileLoader(name, str(path or library()))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader))
    loader.exec_module(module)
    return module


def compiled(name):
    """The compiled module `name` ("numpy._core._multiarray_umath"), also as long as
    `import numpy` does not work: then empty packages stand in for `numpy` and `numpy._core`."""
    if "numpy" not in sys.modules:
        try:
            import numpy  # noqa: F401
        except (NotImplementedError, ImportError, AttributeError, TypeError):
            stub_packages()
    return importlib.import_module(name)


def stub_packages():
    for name in [n for n in sys.modules if n.split(".")[0] == "numpy"]:
        # The compiled module has put its classes into `numpy.dtypes`.
        is_compiled = isinstance(sys.modules[name].__spec__.loader, importlib.machinery.ExtensionFileLoader)
        if not is_compiled and name != "numpy.dtypes":
            del sys.modules[name]
    for name in ("numpy", "numpy._core"):
        module = types.ModuleType(name)
        module.__path__ = [str(package().joinpath(*name.split(".")[1:]))]
        sys.modules[name] = module
    sys.modules["numpy"]._core = sys.modules["numpy._core"]
    sys.modules["numpy"]._NoValue = importlib.import_module("numpy._globals")._NoValue
    try:
        importlib.import_module("numpy._core.multiarray")
    except (NotImplementedError, ImportError, AttributeError, TypeError):
        # `numpy._core._internal` only needs the names in it.
        module = types.ModuleType("numpy._core.multiarray")
        vars(module).update(vars(sys.modules["numpy._core._multiarray_umath"]))
        sys.modules["numpy._core.multiarray"] = module
    try:
        # What the texts of dtypes ask for.
        names = importlib.import_module("numpy._core.numerictypes")
        vars(sys.modules["numpy"]).update({name: getattr(names, name) for name in names.__all__})
        sys.modules["numpy"].generic = names.generic
        sys.modules["numpy"].dtypes = importlib.import_module("numpy.dtypes")
    except (NotImplementedError, ImportError, AttributeError, TypeError):
        pass
    try:
        importlib.import_module("numpy._core.arrayprint")
    except (NotImplementedError, ImportError, AttributeError, TypeError):
        printing = sys.modules["numpy._core"].arrayprint = types.ModuleType("numpy._core.arrayprint")
        printing._get_legacy_print_mode = lambda: sys.maxsize
    for name in ("numpy.lib", "numpy.lib.array_utils"):  # for `numpy.random`
        sys.modules[name] = types.ModuleType(name)
    umath = importlib.import_module("numpy._core._multiarray_umath")
    sys.modules["numpy.lib.array_utils"].normalize_axis_index = umath.normalize_axis_index


_selftest = None


def selftest():
    """`_rustynumpy`: the runtime made callable."""
    global _selftest
    if _selftest is None:
        compiled("numpy._core._multiarray_umath")
        _selftest = load("_rustynumpy")
    return _selftest


class errstate:
    """`np.errstate`"""

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def __enter__(self):
        u = compiled("numpy._core._multiarray_umath")
        self.variable = u._extobj_contextvar
        self.token = self.variable.set(u._make_extobj(**self.kwargs))

    def __exit__(self, *exc):
        self.variable.reset(self.token)


# ----------------------------------------------------------------------------------------
# the real NumPy

WORKER = """
import contextlib, io, pickle, sys, warnings
import numpy, numpy as np
from outcome import outcome
stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
sys.stdout = sys.stderr
while True:
    try:
        source, name, args = pickle.load(stdin)
    except EOFError:
        break
    mu = np.umath = np._core._multiarray_umath
    scope = {"np": np, "mu": mu, "numpy": numpy, "sys": sys, "warnings": warnings}
    def call():
        if name is None:
            return eval(source, scope)
        exec(source, scope)
        return scope[name](*args)
    result = outcome(call)
    try:
        data = pickle.dumps(result)
    except Exception as e:
        data = pickle.dumps(("unpicklable", repr(e), repr(result)))
    stdout.write(data)
    stdout.flush()
"""

_worker = None
# Where the other process runs, as some tests write files.
_directory = None


def _ask(source, name, args):
    global _worker, _directory
    if _worker is None or _worker.poll() is not None:
        _directory = _directory or tempfile.TemporaryDirectory(prefix="rustynumpy-")
        python = os.environ.get("REAL_NUMPY_PYTHON", sys.executable)
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONDEVMODE")}
        env["PYTHONPATH"] = str(pathlib.Path(__file__).parent)
        _worker = subprocess.Popen(
            [python, "-c", WORKER],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=env,
            cwd=_directory.name,
        )
    pickle.dump((source, name, args), _worker.stdin)
    _worker.stdin.flush()
    kind, *rest = pickle.load(_worker.stdout)
    if kind == "unpicklable":
        raise TypeError(f"return plain Python objects from real(): {rest}")
    return (kind, *rest)


def forget():
    """Let the next question to the real NumPy go to a new process, for answers that depend on what
    NumPy did before."""
    if _worker is not None and not _worker.stdin.closed:
        _worker.stdin.close()
        _worker.stdout.close()
        _worker.wait()


@pytest.fixture(scope="module", autouse=True)
def fresh_numpy():
    """A new process with the real NumPy for every file. What NumPy remembers of earlier calls
    changes some of its messages, as its caches of ufunc loops do, and a few results."""
    yield
    forget()


def pytest_unconfigure():
    forget()
    if _directory is not None:
        _directory.cleanup()


def real_outcome(what, *args):
    """Like `outcome`, with the real NumPy: `("value", v)` or `("raises", class, message)`."""
    if isinstance(what, str):
        return _ask(what, None, ())
    return _ask(textwrap.dedent(inspect.getsource(what)), what.__name__, args)


def real(what, *args):
    """Evaluate an expression, or call a function that needs nothing but `np`, `sys`, `warnings`
    and its arguments, with the real NumPy. Arguments and result are plain Python objects."""
    kind, *rest = real_outcome(what, *args)
    if kind != "value":
        raise AssertionError(f"the real NumPy raises {rest[0]}: {rest[1]}")
    return rest[0]


# ----------------------------------------------------------------------------------------
# the same code with both


def np():
    """What stands for `np` in tests of single modules: the names that are there already."""
    module = compiled("numpy._core._multiarray_umath")
    namespace = types.SimpleNamespace(**(vars(sys.modules["numpy"]) | vars(module)))
    namespace.errstate = errstate
    if "numpy.random" in sys.modules:
        namespace.random = sys.modules["numpy.random"]
    namespace.nan = float("nan")
    namespace.umath = module
    # Where `pickle` and `like=` look for them.
    for name in ("ndarray", "dtype", "array", "zeros", "empty", "arange"):
        if not hasattr(sys.modules["numpy"], name):
            setattr(sys.modules["numpy"], name, getattr(module, name))
    if not hasattr(sys.modules["numpy"], "matrix"):
        # `ufunc.outer` looks for matrices.
        sys.modules["numpy"].matrix = type("matrix", (module.ndarray,), {})
    return namespace


def same(function, *args):
    """Run a function that needs nothing but `np`, `sys`, `warnings` and its arguments with both
    libraries. Everything about the results must be the same: see `shown.show`. Returns it."""
    from shown import observe

    name = function.__name__
    source = textwrap.dedent(inspect.getsource(function))
    assert source.startswith("def "), "same() needs a function made with `def`"
    scope = {"np": np(), "mu": compiled("numpy._core._multiarray_umath"), "sys": sys, "warnings": warnings}
    exec(source, scope)
    got = observe(scope[name], *args)
    source += f"\ndef observed(*args):\n    from shown import observe\n    return observe({name}, *args)\n"
    kind, *want = _ask(source, "observed", args)
    assert kind == "value", want
    assert got == want[0], f"{name}{args}"
    return got[0]


def same_each(function, *args, late=None):
    """Like `same` for a function that gets a function `t` in front of its arguments and calls it
    with every small function whose result, errors and warnings must be the same.

    `late` names packages with conversions between dtypes. Differences that come from missing
    conversions do not count."""
    from shown import observe

    name = function.__name__
    source = textwrap.dedent(inspect.getsource(function))
    source = source[source.index("def "):]  # without decorators
    scope = {"np": np(), "sys": sys, "warnings": warnings}
    exec(source, scope)
    got = []
    is_missing = re.compile(
        r"is not implemented yet|has no kernel for|the rule 'unsafe'|cannot cast dtype .* to <class"
        r"|Cannot cast ufunc .* from dtype\('<[mM]8|Can't cast from structure|invalid literal for int"
        r"|\['dtype', '\|O', .*\['dtype', '<m8|^\[\('value', \['tuple', \['dtype', '\|O'"
        r"|^\[\('value', \['list', \['tuple', 'None', 'True'\]"  # calls of `__array__`
    )
    try:
        scope[name](lambda f: got.append(observe(f)), *args)
    except TypeError as error:
        if late and is_missing.search(str(error)):
            pytest.xfail(f"late: needs {late}")
        raise
    source += (
        "\ndef observed(*args):\n    from shown import observe\n    seen = []\n"
        f"    {name}(lambda f: seen.append(observe(f)), *args)\n    return seen\n"
    )
    kind, *want = _ask(source, "observed", args)
    assert kind == "value", want
    assert len(got) == len(want[0]) > 0
    different = [i for i, (g, w) in enumerate(zip(got, want[0])) if g != w]
    if late and different:
        different = [i for i in different if not is_missing.search(str(got[i]))]
        if not different:
            pytest.xfail(f"late: needs {late}")
    differences = [f"{i}: {got[i]}\n    NumPy: {want[0][i]}" for i in different]
    assert not differences, "\n".join(differences[:20])


def is_late(got):
    """Is this what core says if it does not have the code for a conversion or an operation yet?"""
    return re.search(
        r"NotImplementedError|the rule 'unsafe'|from dtype\('(<[mM]8.*?)'\) to dtype\('\1'\)"
        r"|cannot cast dtype \S+ to <class 'numpy.dtypes.(DateTime|TimeDelta)64DType'>"
        r"|signature matching types .*(Str|Bytes)DType",
        got,
    )


def same_items(function, *args, waiting=()):
    """`same` for a function that returns a list of pairs: names, and what `observe` says. Items for
    which code is still missing in other packages do not count, but then the test is skipped. `waiting`
    are names of items for which that cannot be seen, because the error is caught on the way."""
    source = textwrap.dedent(inspect.getsource(function))
    scope = {"np": np(), "sys": sys, "warnings": warnings}
    exec(source, scope)
    got = scope[function.__name__](*args)
    kind, *want = _ask(source, function.__name__, args)
    assert kind == "value", want
    assert [name for name, _ in got] == [name for name, _ in want[0]]
    late, ours, real = [], [], []
    for mine, theirs in zip(got, want[0]):
        if mine != theirs:
            if mine[0] in waiting or is_late(str(mine).replace("\\", "")):
                late.append(mine[0])
            else:
                ours.append(mine)
                real.append(theirs)
    assert ours == real
    if late:
        pytest.skip(f"late: {late}")


def same_line(line, late=None):
    """`same` for a line of a table from `lines`: expressions and statements between `;;`, of which
    the last is the result."""
    from shown import observe

    parts = [part.strip() if "\n" not in part else part for part in line.replace("\\n", "\n").split(";;")]
    try:
        compile(parts[-1], line, "eval")
    except SyntaxError:
        parts.append("a")  # a statement: what became of `a`?
    body = textwrap.indent("\n".join(parts[:-1]), "    ")
    source = f"def run():\n{body}\n    return {parts[-1]}\n"
    scope = {"np": np(), "mu": compiled("numpy._core._multiarray_umath"), "sys": sys, "warnings": warnings}
    exec(source, scope)
    got = observe(scope["run"])
    source += "def observed():\n    from shown import observe\n    return observe(run)\n"
    kind, *want = _ask(source, "observed", ())
    assert kind == "value", want
    if late and got != want[0]:
        # As soon as everything is there, the test counts.
        missing = pytest.skip if "NotImplementedError" in str(got) else pytest.xfail
        missing(f"late: needs {late}")
    assert got == want[0]


def lines(table):
    """Parameters for tests with `same_line`: a line each, with the package it waits for if there is
    a comment `# late: needs ...` above its block."""
    params, late = [], None
    for line in table.strip().split("\n"):
        if not line:
            late = None
        elif line.startswith("# late: needs "):
            late = line.removeprefix("# late: needs ")
        elif not line.startswith("#"):
            params.append(pytest.param(line, late, id=line[:80]))
    return pytest.mark.parametrize("line, late", params)
