"""Every compiled module exists and has the names that NumPy's has."""

import functools
import json
import subprocess
import sys

import pytest
from conftest import ROOT, TOOLS, compiled, library, load, real

EXPECTED = json.loads((TOOLS / "exports.json").read_text(encoding="utf8"))
HERE = ROOT / "crates/python/tests"


@functools.cache
def loaded(directory, *order):
    command = [sys.executable, "-X", "dev", HERE / "load_all.py", library(), directory, *order]
    done = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert done.returncode == 0, done.stderr
    assert done.stderr == ""
    return json.loads(done.stdout)


@pytest.fixture(scope="session")
def modules(tmp_path_factory):
    return loaded(tmp_path_factory.mktemp("links"))


def test_all_modules_load_from_one_file(modules):
    assert sorted(modules) == sorted(EXPECTED)


def test_order_does_not_matter(modules, tmp_path):
    assert loaded(tmp_path, "reversed") == modules


@pytest.mark.parametrize("module", EXPECTED)
def test_names(modules, module):
    assert set(modules[module]["exports"]) == set(EXPECTED[module]["exports"])
    assert modules[module]["doc"] == EXPECTED[module]["doc"]


def test_whole_docstring(modules):
    want = real("__import__('numpy.random.bit_generator').random.bit_generator.__doc__")
    assert modules["numpy.random.bit_generator"]["whole_doc"] == want


# Kinds of our placeholders: `missing_object` can stand for anything.
KINDS = {"function": "function", "ufunc": "ufunc", "type": "type"}


@pytest.mark.parametrize("module", EXPECTED)
def test_exports(modules, module):
    """What is ported looks exactly like the original; the rest has the right kind and name."""
    wrong = []
    placeholders = set(modules[module]["placeholders"])
    cython = module.startswith("numpy.random")
    for name, want in EXPECTED[module]["exports"].items():
        got = modules[module]["exports"][name]
        if name in placeholders:
            if want["kind"] in KINDS and got["kind"] != want["kind"]:
                wrong.append((name, got["kind"], want["kind"]))
            fields = {"function": ["name"], "type": ["name", "metaclass"], "ufunc": ["name", "nin", "nout"]}
            if cython and want["kind"] == "function":
                continue  # some are bound methods with other names
            compared = fields.get(want["kind"], [])
            if name == "_pickleable_module_global_ufunc":
                compared.remove("name")  # "_pickleable_module_global.ufunc"
            if want.get("metaclass") == "abc.ABCMeta":
                compared.remove("metaclass")
        elif name in ("PCG64", "_MT19937", "normalize_axis_index", "__pyx_capi__", "__test__") and cython:
            continue  # from other modules, or facts about C and docstrings
        else:
            compared = [k for k in want if k not in ("basicsize", "itemsize", "members")]
            if cython and want["kind"] == "function":
                compared = ["kind", "name", "module", "doc"]
            missing = {k: v for k, v in want.get("members", {}).items()
                       if not k.startswith("__pyx") and k not in got["members"]}
            # late: needs Y2
            if missing and name != "dtype":
                wrong.append((name, "missing members", missing))
        wrong += [(name, k, got.get(k), want[k]) for k in compared if got.get(k) != want[k]]
    assert wrong == []


def test_not_ported_says_so():
    umath = compiled("numpy._core._multiarray_umath")
    calls = {name: getattr(umath, name) for name in dir(umath) if not name.startswith("__")}
    found = 0
    for name, value in calls.items():
        cls = value if isinstance(value, type) else type(value)
        if "_not_ported" not in vars(cls) and not isinstance(getattr(value, "__self__", None), str):
            continue
        found += 1
        shown = {"true_divide": "divide", "conj": "conjugate", "mod": "remainder"}.get(name, name)
        with pytest.raises(NotImplementedError) as e:
            value(1, 2)
        assert str(e.value) == f"numpy._core._multiarray_umath.{shown} is not ported yet"
    if not found:
        pytest.skip("everything is ported")


def test_second_module_object():
    """The modules written in C exist once per process, as in NumPy."""
    compiled("numpy._core._multiarray_umath")
    for name in ("numpy._core._multiarray_umath", "numpy._core._multiarray_tests"):
        compiled(name)
        with pytest.raises(ImportError, match="^cannot load module more than once per process$"):
            load(name)


def test_other_interpreters_are_refused():
    code = f"""
import sys; sys.path[:0] = [{str(HERE)!r}]
from conftest import load
load("numpy._core._simd", {str(library())!r})
"""
    try:
        import _interpreters
    except ImportError:
        pytest.skip("needs Python 3.13")
    interpreter = _interpreters.create("isolated")
    failure = _interpreters.exec(interpreter, code)
    _interpreters.destroy(interpreter)
    assert failure.type.__name__ == "ImportError"
    assert "does not support loading in subinterpreters" in failure.msg


def test_gil_is_used():
    """Loading the library must not promise that it works without the GIL."""
    compiled("numpy._core._multiarray_umath")
    assert getattr(sys, "_is_gil_enabled", lambda: True)()
