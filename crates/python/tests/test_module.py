"""The small functions and constants of `_multiarray_umath`: CPU features, docstrings, memory
handlers, switches, C API capsules."""

import ctypes
import os
import subprocess
import sys
import warnings

import pytest
from conftest import ROOT, compiled, library, real, real_outcome, selftest
from outcome import outcome


@pytest.fixture(scope="module")
def umath():
    return compiled("numpy._core._multiarray_umath")


# ----------------------------------------------------------------------------------------
# CPU features

INFO = """
import sys, warnings
{load}
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    try:
        {get}
        print([k for k, v in m.__cpu_features__.items() if v], m.__cpu_baseline__, m.__cpu_dispatch__)
        info = m.__cpu_targets_info__
        print([(f, s, sorted(t.items())) for f, d in info.items() for s, t in d.items()])
    except Exception as e:
        print(type(e).__name__, e)
print([(w.category.__name__, str(w.message)) for w in caught])
"""
# Without `numpy/__init__.py`, which would wrap the errors.
WITHOUT_INIT = """
import importlib.util, types
root = importlib.util.find_spec("numpy").submodule_search_locations[0]
for name in ("numpy", "numpy._core"):
    sys.modules[name] = types.ModuleType(name)
    sys.modules[name].__path__ = [root + name[5:].replace(".", "/")]
"""
REAL = {
    "load": WITHOUT_INIT,
    "get": "import numpy._core._multiarray_umath as m",
}
OURS = {
    "load": WITHOUT_INIT + f"sys.path.insert(0, {str(ROOT / 'crates/python/tests')!r}); from conftest import load",
    "get": f"m = load('numpy._core._multiarray_umath', {str(library())!r})",
}


@pytest.mark.parametrize("variables", [
    {}, {"NPY_DISABLE_CPU_FEATURES": "X86_V3"}, {"NPY_DISABLE_CPU_FEATURES": "X86_V4,AVX512_ICL AVX512_SPR"},
    {"NPY_ENABLE_CPU_FEATURES": "X86_V3"}, {"NPY_ENABLE_CPU_FEATURES": "X86_V2"}, {"NPY_ENABLE_CPU_FEATURES": ""},
    {"NPY_ENABLE_CPU_FEATURES": "X86_V3 X86_V3\tX86_V2,"}, {"NPY_DISABLE_CPU_FEATURES": "X86_V2 X86_V3"},
    {"NPY_ENABLE_CPU_FEATURES": "X86_V3", "NPY_DISABLE_CPU_FEATURES": "X86_V4"},
    {"NPY_ENABLE_CPU_FEATURES": "X86_V3", "NPY_DISABLE_CPU_FEATURES": ""},
    {"NPY_ENABLE_CPU_FEATURES": "nope, AVX2 X86_V3"}, {"NPY_DISABLE_CPU_FEATURES": "a\nb\x0bc\x0cx86_v3"},
    {"NPY_DISABLE_CPU_FEATURES": "x" * 1023}, {"NPY_DISABLE_CPU_FEATURES": "x" * 1024},
    {"NPY_DISABLE_CPU_FEATURES": "X86_V3 X86_V3"}, {"NPY_ENABLE_CPU_FEATURES": "AVX512_SPR"},
    {"NPY_DISABLE_CPU_FEATURES": "\u00e4"},
])
def test_cpu_features(variables):
    python = os.environ.get("REAL_NUMPY_PYTHON", sys.executable)
    outputs = []
    for interpreter, parts in ((sys.executable, OURS), (python, REAL)):
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | variables
        done = subprocess.run([interpreter, "-c", INFO.format(**parts)], env=env, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        outputs.append(done.stdout)
    assert outputs[0] == outputs[1]


def test_simd_reads_the_environment_too():
    code = f"import sys\n{OURS['load']}\nload('numpy._core._simd', {str(library())!r})"
    env = os.environ | {"NPY_DISABLE_CPU_FEATURES": "X86_V2"}
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert "RuntimeError: During parsing environment variable: 'NPY_DISABLE_CPU_FEATURES':" in done.stderr


# ----------------------------------------------------------------------------------------
# add_docstring


def docstring_messages():
    import types

    from numpy._core._multiarray_umath import add_docstring

    class Heap:
        pass

    class Other:
        "text"

        @property
        def __dict__(self):
            raise ValueError

    class Closed:
        __slots__ = ()

    class Odd:
        __doc__ = 3

    def function():
        pass

    results = []
    for args in [(len, "x"), (int, "x"), (str.join, "x"), (types.FunctionType.__code__, "x"),
                 (types.FunctionType.__globals__, "x"), (1, "x"), (Heap, "new"), (Heap, "new"), (Heap, "other"),
                 (Heap(), "new"), (Heap(), "other"), (Other, "text"), (Other, "x"), (Closed(), "x"), (function, "x"),
                 (function, "x"), (function, "y"), (Odd(), "x"), (None, "x"), (len, 3), (len, None), (len,), (),
                 (len, "x", 3), (function, "\ud800"), (len, len.__doc__), (dict.fromkeys, "x")]:
        try:
            add_docstring(*args)
            results.append(args[0].__doc__)
        except Exception as e:
            results.append((type(e).__name__, str(e)))
    return results


def test_add_docstring_messages(umath):
    assert docstring_messages() == real(docstring_messages)


def test_add_docstring():
    """Functions, types, methods, getters and members of our own."""
    code = """
import sys, gc, inspect
sys.path.insert(0, {tests!r})
import conftest
class Config: pass
conftest.pytest_configure(Config())
s = conftest.selftest()
add = conftest.compiled("numpy._core._multiarray_umath").add_docstring
N = s.Node
for thing in (s.panic, N, N.children, N.double, N.number):
    assert thing.__doc__ is None, thing
    for _ in range(2):
        add(thing, "children($self, /)\\n--\\n\\nText \\u00e4.")
    assert thing.__doc__.endswith("Text \\u00e4."), thing.__doc__
    try:
        add(thing, "other")
    except RuntimeError as e:
        name = {{N: "_rustynumpy.Node"}}.get(thing) if thing is N else thing.__name__
        assert str(e) == f"{{name}} method already has a different docstring", e
    else:
        raise AssertionError(thing)
assert N.children.__doc__ == "Text \\u00e4." and N.children.__text_signature__ == "($self, /)"
assert N(3).double == 6 and N(3).number == 3
class Sub(N): pass
assert Sub.__doc__ is None
# A class that goes away frees the docstring it got.
class Heap: pass
add(Heap, "x" * 1000)
assert Heap.__doc__ == "x" * 1000
del Heap
gc.collect()
print("done")
""".format(tests=str(ROOT / "crates/python/tests"))
    done = subprocess.run([sys.executable, "-X", "dev", "-c", code], capture_output=True, text=True)
    assert (done.stdout, done.stderr) == ("done\n", "")
    code = code.split("N = s.Node")[0] + "assert add(1) is None and add(s.panic, 'x') is None; print(s.panic.__doc__)"
    done = subprocess.run([sys.executable, "-OO", "-c", code], capture_output=True, text=True)
    assert (done.stdout, done.stderr) == ("None\n", "")


# ----------------------------------------------------------------------------------------
# switches and handlers


def test_switches(umath):
    policy, huge = umath._set_numpy_warn_if_no_mem_policy, umath._set_madvise_hugepage
    assert policy([1]) is False and policy(0) is True and policy("") is False
    first = umath._get_madvise_hugepage()
    assert huge(True) is first and umath._get_madvise_hugepage() is True
    assert huge(first) is True and umath._get_madvise_hugepage() is first

    class Bad:
        def __bool__(self):
            raise KeyError

    for function in (policy, huge):
        with pytest.raises(KeyError):
            function(Bad())


def test_policy_from_the_environment():
    code = f"import sys\n{OURS['load']}\n{OURS['get']}\nprint(m._set_numpy_warn_if_no_mem_policy(False))"
    for value, want in [("1", "True"), ("10", "True"), ("0", "False"), ("", "False"), ("01", "False")]:
        env = os.environ | {"NUMPY_WARN_IF_NO_MEM_POLICY": value}
        done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
        assert done.stdout.strip() == want, done.stderr


def blas_calls():
    from numpy._core._multiarray_umath import _blas_supports_fpe as f

    result = [f(None), f(False), f(None), f(True), f(None)]
    for value in (1, 0, "x", 1.0):
        try:
            f(value)
        except TypeError as e:
            result.append(str(e))
    return result


def test_blas_supports_fpe(umath):
    assert blas_calls() == real(blas_calls)


@pytest.mark.parametrize("call", [
    "m.get_handler_name()", "m.get_handler_version()", "m.get_handler_name(1)", "m.get_handler_version('a')",
    "m.get_handler_name(1, 2)", "m.get_handler_version(1, 2)", "m._get_ndarray_c_version()",
    "m.set_datetimeparse_function()", "m.set_datetimeparse_function(1, a=2)", "m._reload_guard(1)",
])
def test_calls(umath, call):
    want = real_outcome(f"eval({call!r}, {{'m': __import__('numpy._core._multiarray_umath', fromlist=['x'])}})")
    assert outcome(eval, call, {"m": umath}) == want


def test_handler_name_without_end(umath):
    """The name in `PyDataMem_Handler` has 127 bytes, all of which can be used."""
    import contextvars
    import gc

    class Handler(ctypes.Structure):
        _fields_ = [("name", ctypes.c_char * 127), ("version", ctypes.c_uint8), ("rest", ctypes.c_void_p * 5)]

    umath.get_handler_name()
    [variable] = [o for o in gc.get_objects() if type(o) is contextvars.ContextVar and o.name == "current_allocator"]
    new = pythonapi.PyCapsule_New
    new.restype, new.argtypes = ctypes.py_object, [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    handler = Handler(b"x" * 127, 7)
    capsule_name = b"mem_handler"
    token = variable.set(new(ctypes.addressof(handler), capsule_name, None))
    try:
        assert umath.get_handler_name() == "x" * 127 and umath.get_handler_version() == 7
    finally:
        variable.reset(token)
    assert umath.get_handler_name() == "default_allocator"


def test_reload_guard():
    code = f"""
import sys, warnings
{OURS['load']}
{OURS['get']}
def reload():
    m._reload_guard()
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    reload()
    assert caught == []
    reload()  # line 11
    reload()
print([(w.category.__name__, str(w.message), w.lineno) for w in caught])
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.stderr == ""
    text = ("The NumPy module was reloaded (imported a second time). This can in some cases result in small but "
            "subtle issues and is discouraged.")
    lines = [i for i, line in enumerate(code.splitlines(), 1) if line.strip().startswith("reload()")]
    assert eval(done.stdout) == [("UserWarning", text, line) for line in lines[1:]]


def test_entry_point():
    tests = compiled("numpy._core._multiarray_tests")
    f = tests.npy_import_entry_point
    assert f("os.path:join") is os.path.join and f("collections:abc.Sequence").__name__ == "Sequence"
    for name in ["os", "os:", ":os", "os:nope", "nowhere_at_all:x", "a.b:c:d", 3, "\u00e4:x"]:
        want = real_outcome(f"__import__('numpy._core._multiarray_tests', fromlist=['x']).npy_import_entry_point({name!r})")
        assert outcome(f, name) == want, name


# ----------------------------------------------------------------------------------------
# capsules

pythonapi = ctypes.pythonapi
pythonapi.PyCapsule_GetPointer.restype = ctypes.c_void_p
pythonapi.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]


def table(capsule, length):
    pointer = pythonapi.PyCapsule_GetPointer(capsule, None)
    return (ctypes.c_void_p * length).from_address(pointer)


def test_datetime_units(umath):
    units = table(umath.DATETIMEUNITS, 15)
    names = [ctypes.string_at(p).decode() for p in units]
    assert names == "Y M W <invalid> D h m s ms us ns ps fs as generic".split()


def test_c_api_versions(umath):
    api = table(umath._ARRAY_API, 379)
    call = lambda i, kind=ctypes.c_uint: ctypes.PYFUNCTYPE(kind)(api[i])()  # noqa: E731
    assert call(0) == umath._get_ndarray_c_version() == 0x2000000
    assert call(211) == 0x16
    assert call(210) == {"little": 1, "big": 2}[sys.byteorder]


def api_layout():
    """Which entries of the tables are null, and which are types with which name."""
    import ctypes

    import numpy._core._multiarray_umath as m

    get = ctypes.pythonapi.PyCapsule_GetPointer
    get.restype, get.argtypes = ctypes.c_void_p, [ctypes.py_object, ctypes.c_char_p]
    types = {id(v): k for k, v in vars(m).items() if isinstance(v, type) and k != "error"}
    types[id(type(m.add))] = "ufunc"
    result = {}
    for name, length in (("_ARRAY_API", 379), ("_UFUNC_API", 49)):
        entries = (ctypes.c_void_p * length).from_address(get(getattr(m, name), None))
        result[name] = [types.get(p, "set" if p else None) for p in entries]
    return result


def test_c_api_layout(umath):
    got, want = api_layout(), real(api_layout)
    for name in want:
        assert got[name] == want[name], name


def test_c_api_booleans(umath):
    """`_PyArrayScalar_BoolValues` is an array of the two objects, with 24 bytes each."""
    import numpy as np

    both = table(umath._ARRAY_API, 379)[9]
    assert [id(np.False_), id(np.True_)] == [both, both + 24]


def dtype_classes():
    import ctypes

    import numpy._core._multiarray_umath as m

    get = ctypes.pythonapi.PyCapsule_GetPointer
    get.restype, get.argtypes = ctypes.c_void_p, [ctypes.py_object, ctypes.c_char_p]
    entries = (ctypes.c_void_p * 379).from_address(get(m._ARRAY_API, None))
    return [ctypes.cast(entries[i], ctypes.py_object).value.__name__ for i in [*range(320, 360), 366, 367, 368]]


def test_c_api_dtype_classes(umath):
    assert dtype_classes() == real(dtype_classes)


def test_c_functions_raise(umath):
    api, ufunc = table(umath._ARRAY_API, 379), table(umath._UFUNC_API, 49)
    from_type = ctypes.PYFUNCTYPE(ctypes.py_object, ctypes.c_int)(api[45])
    text = "the function PyArray_DescrFromType of NumPy's C API is not ported yet"
    with pytest.raises(NotImplementedError, match=text):
        from_type(3)
    incref = ctypes.PYFUNCTYPE(ctypes.c_int, ctypes.py_object)(api[42])
    with pytest.raises(NotImplementedError, match="PyArray_INCREF"):
        incref(None)
    register = ctypes.PYFUNCTYPE(ctypes.c_int, ctypes.py_object)(ufunc[2])
    with pytest.raises(NotImplementedError, match="PyUFunc_RegisterLoopForType"):
        register(None)


def test_import_array_of_a_compiled_package(tmp_path, umath):
    """What `import_array()` checks, in the order in which it does."""
    capsule = umath._ARRAY_API
    assert type(capsule).__name__ == "PyCapsule"
    assert pythonapi.PyCapsule_GetPointer(capsule, None)
    with pytest.raises(ValueError):
        pythonapi.PyCapsule_GetPointer(capsule, b"name")


def test_constants(umath):
    assert umath._flagdict["WRITEABLE"] == 1024
    assert umath._extobj_contextvar.name == "numpy.ufunc.extobj"
    assert umath.error is Exception
    lapack = compiled_or_loaded("numpy.linalg.lapack_lite")
    assert issubclass(lapack.LapackError, Exception)
    assert repr(lapack.LapackError) == "<class 'numpy.linalg.lapack_lite.LapackError'>"


def compiled_or_loaded(name):
    from conftest import load

    return sys.modules.get(name) or sys.modules.setdefault(name, load(name))


def test_selftest_is_not_part_of_numpy():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert selftest().__name__ == "_rustynumpy"
