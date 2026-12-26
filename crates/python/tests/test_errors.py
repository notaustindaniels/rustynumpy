"""Errors of the core crates as Python exceptions, warnings, and panics."""

import subprocess
import sys
import traceback
import warnings

import pytest
from conftest import ROOT, compiled, errstate, real, real_outcome, selftest
from outcome import outcome

BUILTIN = """ValueError TypeError IndexError KeyError AttributeError NameError ZeroDivisionError OverflowError
FloatingPointError MemoryError NotImplementedError RuntimeError RecursionError BufferError OSError
FileNotFoundError EOFError LookupError SyntaxError SystemError StopIteration AssertionError Warning""".split()


@pytest.mark.parametrize("name", BUILTIN)
def test_builtin_classes(name):
    with pytest.raises(BaseException) as e:
        selftest().raise_core(name, "a 'message' \u00e4")
    assert type(e.value).__name__ == name
    assert e.value.args == ("a 'message' \u00e4",)
    with pytest.raises(BaseException) as e:
        selftest().raise_core(name, "")
    assert e.value.args == ()


@pytest.mark.parametrize("name, module", [
    ("TooHardError", "numpy.exceptions"),
    ("DTypePromotionError", "numpy.exceptions"),
    ("BadZipFile", "zipfile"),
    ("error", "zlib"),
])
def test_imported_classes(name, module):
    with pytest.raises(Exception) as e:
        selftest().raise_core(name, "text")
    assert type(e.value) is getattr(sys.modules[module], name)
    assert str(e.value) == "text"


@pytest.mark.parametrize("name, base", [
    ("UnicodeEncodeError", ValueError), ("UnicodeDecodeError", ValueError), ("_UFuncNoLoopError", TypeError),
    ("_UFuncBinaryResolutionError", TypeError), ("_UFuncInputCastingError", TypeError),
    ("_UFuncOutputCastingError", TypeError),
])
def test_classes_that_need_details(name, base):
    """Without the details they are made of, the base class carries the message."""
    with pytest.raises(base) as e:
        selftest().raise_core(name, "text")
    assert type(e.value) is base and str(e.value) == "text"


def axis_error(axis, ndim, prefix):
    try:
        np.lib.array_utils.normalize_axis_index(axis, ndim, prefix)  # noqa: F821
    except IndexError as e:
        return type(e).__module__, type(e).__name__, str(e), e.args, e.axis, e.ndim, e._msg


@pytest.mark.parametrize("prefix", [None, "the axis"])
def test_axis_error(prefix):
    with pytest.raises(IndexError) as e:
        selftest().raise_axis(4, 2, prefix)
    e = e.value
    got = type(e).__module__, type(e).__name__, str(e), e.args, e.axis, e.ndim, e._msg
    assert got == real(axis_error, 4, 2, prefix)
    assert isinstance(e, ValueError)


def test_unicode_encode_error():
    for text in ("a\u20acb", "a\ud800b", "a\U0001f600", "a\x80"):
        with pytest.raises(UnicodeEncodeError) as want:
            text.encode("ascii")
        with pytest.raises(UnicodeEncodeError) as got:
            selftest().encode_ascii([ord(c) for c in text])
        assert got.value.args == want.value.args
        assert str(got.value) == str(want.value)


def test_exceptions_keep_their_identity():
    s = selftest()

    class Mine(Exception):
        pass

    for original in (Mine("x", 3), KeyboardInterrupt(), StopIteration(4)):
        with pytest.raises(BaseException) as e:
            s.round_trip(original)
        assert e.value is original

    def raising():
        raise original

    original = Mine("again")
    try:
        raising()
    except Mine as e:
        with pytest.raises(Mine) as again:
            s.round_trip(e)
    names = [f.name for f in traceback.extract_tb(again.value.__traceback__)]
    assert "raising" in names


def test_causes():
    s = selftest()
    cause = KeyError("the reason")
    with pytest.raises(TypeError, match="^text$") as e:
        s.raise_from("text", cause)
    assert type(e.value.__cause__) is ValueError and str(e.value.__cause__) == "between"
    assert e.value.__cause__.__cause__ is cause
    assert e.value.__suppress_context__


def test_panics_become_exceptions(capfd):
    with pytest.raises(SystemError, match="^rustynumpy internal error: no reason$"):
        selftest().panic()
    capfd.readouterr()


# ----------------------------------------------------------------------------------------
# warnings


@pytest.mark.parametrize("name", ["RuntimeWarning", "DeprecationWarning", "PendingDeprecationWarning",
                                  "FutureWarning", "UserWarning", "ImportWarning"])
def test_warnings(name):
    s = selftest()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        s.warn(name, "text \u00e4 % {}")
    [w] = caught
    assert w.category.__name__ == name and str(w.message) == "text \u00e4 % {}"
    assert w.filename == __file__, "stack level 1"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(Warning, match="^text$") as e:
            s.warn(name, "text")
    assert type(e.value).__name__ == name


@pytest.mark.parametrize("name", ["ComplexWarning", "VisibleDeprecationWarning"])
def test_warnings_of_numpy(name):
    s = selftest()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(Warning, match="^text$") as e:
            s.warn(name, "text")
    assert type(e.value) is getattr(sys.modules["numpy.exceptions"], name)


# ----------------------------------------------------------------------------------------
# np.errstate

ERRSTATE_CALLS = [
    "make()", "make(divide='ignore')", "make(all='raise')", "make(all='raise', over='print')",
    "make(divide='call', call=print)", "make(invalid='log', call=sys.stderr)", "make(bufsize=16)",
    "make(bufsize=8192 * 2)", "make(divide=None, over=None)", "make(call=None)", "make(all=None, call=None)",
    # errors
    "make(1)", "make(divide='nope')", "make(divide=1)", "make(divide=b'warn')", "make(bufsize=3)", "make(bufsize=-1)",
    "make(bufsize=0)", "make(bufsize=17)", "make(bufsize=2**70)", "make(bufsize='a')", "make(bufsize=int(10e6) + 16)",
    "make(bufsize=int(10e6))", "make(call=3)", "make(nope=3)", "make(all='')", "make(under='Ignore')",
]


def set_and_get(call):
    """The dictionary after the call, or the error."""
    import sys

    import numpy._core._multiarray_umath as u

    token = u._extobj_contextvar.set(eval(call, {"make": u._make_extobj, "sys": sys}))
    try:
        result = u._get_extobj_dict()
        result["call"] = getattr(result["call"], "__name__", type(result["call"]).__name__)
        return list(result.items())
    finally:
        u._extobj_contextvar.reset(token)


@pytest.mark.parametrize("call", ERRSTATE_CALLS)
def test_make_extobj(call):
    compiled("numpy._core._multiarray_umath")
    want = real_outcome(set_and_get, call)
    got = outcome(set_and_get, call)
    if "stderr" in call:  # pytest puts another object there
        got, want = (got[0], got[1][:4] + got[1][5:]), (want[0], want[1][:4] + want[1][5:])
    assert got == want


def test_core_sees_the_state():
    s = selftest()
    assert s.errstate() == (["warn", "warn", "ignore", "warn"], 8192)
    with errstate(divide="raise", over="call", invalid="log", bufsize=160):
        assert s.errstate() == (["raise", "call", "ignore", "log"], 160)
        with errstate(all="ignore"):
            assert s.errstate() == (["ignore"] * 4, 160)
    assert s.errstate() == (["warn", "warn", "ignore", "warn"], 8192)


def test_state_belongs_to_the_context():
    import contextvars
    import threading

    s = selftest()
    seen = []
    with errstate(all="raise"):
        contextvars.Context().run(lambda: seen.append(s.errstate()[0]))
        if not getattr(sys.flags, "thread_inherit_context", 0):
            t = threading.Thread(target=lambda: seen.append(s.errstate()[0]))
            t.start()
            t.join()
    assert all(x == ["warn", "warn", "ignore", "warn"] for x in seen)


def ufunc_errors(mode, flags):
    """What `np.divide` and others do with the flags, for each of which there is an operation."""
    import contextlib
    import io
    import warnings

    calls = []

    class Log:
        def write(self, text):
            calls.append(("write", text))

    call = {"call": lambda *a: calls.append(a), "log": Log()}.get(mode)
    big, one, zero = np.float64(1e308), np.array([1.0]), np.array([0.0])  # noqa: F821
    operations = {1: lambda: np.divide(one, zero), 2: lambda: np.multiply(np.array([big]), 10.0),  # noqa: F821
                  4: lambda: np.multiply(np.array([1e-300]), 1e-300), 8: lambda: np.divide(zero, zero)}  # noqa: F821
    out = io.StringIO()
    with warnings.catch_warnings(record=True) as caught, np.errstate(all=mode, call=call):  # noqa: F821
        warnings.simplefilter("always")
        try:
            operations[flags]()
            error = None
        except FloatingPointError as e:
            error = str(e)
    return calls, [(w.category.__name__, str(w.message)) for w in caught], error


NAMES = {1: "divide", 2: "multiply", 4: "multiply", 8: "divide"}


@pytest.mark.parametrize("mode", ["ignore", "warn", "raise", "call", "log"])
@pytest.mark.parametrize("flags", [1, 2, 4, 8])
def test_reports(mode, flags):
    s = selftest()
    calls = []

    class Log:
        def write(self, text):
            calls.append(("write", text))

    call = {"call": lambda *a: calls.append(a), "log": Log()}.get(mode)
    with warnings.catch_warnings(record=True) as caught, errstate(all=mode, call=call):
        warnings.simplefilter("always")
        kind, *rest = outcome(s.report, NAMES[flags], flags)
    got = calls, [(w.category.__name__, str(w.message)) for w in caught], None if kind == "value" else rest[1]
    assert got == real(ufunc_errors, mode, flags)


def test_report_prints(capfd):
    with errstate(all="print"):
        selftest().report("divide", 1)
    assert capfd.readouterr().err == "Warning: divide by zero encountered in divide\n"


def test_long_names():
    """NumPy writes the messages of warnings and logs into 100 bytes."""
    s = selftest()
    name = "n" * 200
    written = []

    class Log:
        write = written.append

    with warnings.catch_warnings(record=True) as caught, errstate(over="warn", divide="log", call=Log()):
        warnings.simplefilter("always")
        s.report(name, 1 | 2)
    got = [str(w.message) for w in caught], written
    assert got == real(long_names, name)
    assert len(written[0]) == 99


def long_names(name):
    """`PyUFunc_GiveFloatingpointErrors` of the C API takes any name."""
    import ctypes

    written = []

    class Log:
        def write(self, text):
            written.append(text)

    get = ctypes.pythonapi.PyCapsule_GetPointer
    get.restype, get.argtypes = ctypes.c_void_p, [ctypes.py_object, ctypes.c_char_p]
    table = (ctypes.c_void_p * 47).from_address(get(np._core._multiarray_umath._UFUNC_API, None))  # noqa: F821
    report = ctypes.PYFUNCTYPE(ctypes.c_int, ctypes.c_char_p, ctypes.c_int)(table[46])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with np.errstate(over="warn", divide="log", call=Log()):  # noqa: F821
            report(name.encode(), 1 | 2)
    return [str(w.message) for w in caught], written


def test_report_to_a_full_device():
    code = f"""
import sys; sys.path.insert(0, {str(ROOT / "crates/python/tests")!r})
import conftest
class Config: pass
conftest.pytest_configure(Config())
with conftest.errstate(all="print"):
    conftest.selftest().report("divide", 1)
print("done")
"""
    try:
        full = open("/dev/full", "wb")
    except OSError:
        pytest.skip("needs /dev/full")
    with full:
        done = subprocess.run([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=full, text=True)
    assert done.stdout == "done\n"


def test_report_without_callback():
    for mode in ("call", "log"):
        with errstate(all=mode):
            with pytest.raises(NameError) as e:
                selftest().report("divide", 1)
            assert str(e.value) == real(missing_callback, mode)


def missing_callback(mode):
    with np.errstate(all=mode):  # noqa: F821
        try:
            np.divide(np.array([1.0]), 0)  # noqa: F821
        except NameError as e:
            return str(e)


def test_errors_in_callbacks():
    def call(name, flags):
        raise KeyError(name, flags)

    with errstate(all="call", call=call):
        with pytest.raises(KeyError) as e:
            selftest().report("divide", 1)
    assert e.value.args == ("divide by zero", 1)


def test_references_of_the_callback():
    def call(name, flags):
        pass

    before = sys.getrefcount(call)
    for _ in range(100):
        with errstate(all="call", call=call):
            selftest().report("divide", 1)
            selftest().errstate()
    assert sys.getrefcount(call) == before
