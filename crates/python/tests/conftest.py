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
import subprocess
import sys
import textwrap
import types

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
        if not isinstance(sys.modules[name].__spec__.loader, importlib.machinery.ExtensionFileLoader):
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
    scope = {"np": np, "numpy": numpy, "sys": sys, "warnings": warnings}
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


def _ask(source, name, args):
    global _worker
    if _worker is None or _worker.poll() is not None:
        python = os.environ.get("REAL_NUMPY_PYTHON", sys.executable)
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONDEVMODE")}
        env["PYTHONPATH"] = str(pathlib.Path(__file__).parent)
        _worker = subprocess.Popen(
            [python, "-c", WORKER], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env
        )
    pickle.dump((source, name, args), _worker.stdin)
    _worker.stdin.flush()
    kind, *rest = pickle.load(_worker.stdout)
    if kind == "unpicklable":
        raise TypeError(f"return plain Python objects from real(): {rest}")
    return (kind, *rest)


def pytest_unconfigure():
    if _worker is not None:
        _worker.stdin.close()
        _worker.stdout.close()
        _worker.wait()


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
