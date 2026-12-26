"""Arguments: `npy_parse_arguments`, `PyArg_ParseTuple` and the plain converters."""

import ctypes
import itertools
import re
import sys

import pytest
from conftest import compiled, real_outcome, selftest
from outcome import outcome


def helpers():
    return compiled("numpy._core._multiarray_tests")



CALLS = [
    # (positional-only int, arg2, arg3=, *, arg3=)
    "f(1, 2)", "f(1, arg2=2)", "f(1, 2, 3)", "f(1, 2, arg3=3)", "f(1, arg2=2, arg3=3)", "f(1, 2, 3, arg3=4)",
    "f()", "f(1)", "f(arg2=2)", "f(1, 2, 3, 4)", "f(1, 2, 3, 4, 5)", "f(1, 2, arg2=3)", "f(1, 2, arg4=3)",
    "f(1, arg2=2, nonsense=3)", "f(1, nonsense=3)", "f(1, 2, 3, arg2=3)", "f(1, 2, arg3=3, arg2=2)",
    "f(1, 2, **{'': 3})", "f(1, 2, **{'arg3 ': 3})", "f(1, 2, **{'\\ud800': 3})", "f(1, 2, **{'x' * 300: 3})",
    "f('1', 2)", "f(1.5, 2)", "f(2**40, 2)", "f(True, 2)", "f(None, 2)", "f(-2**31, 2)", "f(2**31, 2)",
    "f(1, 2, **{str(b'arg3', 'ascii'): 3})", "f(1, 2, **{type('S', (str,), {})('arg3'): 3})",
    "f(1, 2, **{type('S', (str,), {})('nope'): 3})",
    # both keyword-only
    "g()", "g(1)", "g(arg1=1)", "g(arg1=1, arg2=2)", "g(arg1='a')", "g(arg2=1, arg3=2)", "g(1, 2, arg1=3)",
    "g(arg1=1, arg1_=2)",
]


@pytest.mark.parametrize("call", CALLS)
def test_messages(call):
    m = helpers()
    scope = {"f": m.argparse_example_function, "g": m.threaded_argparse_example_function}
    prefix = "import numpy._core._multiarray_tests as m; f = m.argparse_example_function; "
    want = real_outcome(prefix_call, prefix + "g = m.threaded_argparse_example_function", call)
    assert outcome(eval, call, scope) == want


def prefix_call(setup, call):
    scope = {}
    exec(setup, scope)
    return eval(call, scope)


def method_call(positional, keywords):
    return np.arange(3).argmax(*positional, **keywords)  # noqa: F821


@pytest.mark.parametrize(
    "positional, keywords",
    [((0, None, True), {}), ((0, None, True, 4), {}), ((0,), {"axis": 0}), ((), {"out": None, "axis": 0, "out_": 1}),
     ((0, None), {"keepdims": 1, "axis": 1}), ((), {"nope": 1})],
)
def test_optional_arguments(positional, keywords):
    """The parser with the specification of `ndarray.argmax`, which has only optional ones."""
    want = real_outcome(method_call, positional, keywords)
    assert want[0] == "raises"
    assert outcome(selftest().argmax, *positional, **keywords) == want


def test_values():
    s = selftest()
    a, b, c = object(), object(), object()
    for call in (lambda: s.argmax(a, b, keepdims=c), lambda: s.argmax(a, keepdims=c, out=b),
                 lambda: s.argmax(keepdims=c, axis=a, out=b)):
        x, y, z = call()
        assert x is a and y is b and z is c
    assert s.argmax() == (None, None, None)
    # An argument that is None was not given (`npy_parse_arguments` passes it on; `|out` does not
    # tell the two apart in the functions that use it).
    assert s.argmax(1, None) == (1, None, None)


def test_uninterned_names():
    s = selftest()
    name = "".join(["keep", "dims"])
    assert s.argmax(**{name: 3}) == (None, None, 3)

    class Text(str):
        pass

    assert s.argmax(**{Text("keepdims"): 3}) == (None, None, 3)


def test_converters():
    s = selftest()
    no_value = s.not_none()

    class Index:
        def __index__(self):
            return 5

    assert s.converters() == (None, None, None, None, None, None, 7)
    assert s.converters([], None, 3, Index(), index_or=Index(), not_no_value=0, default=1) == (
        False, None, 3, 5, 5, 0, 1)
    assert s.converters("a", 0, not_no_value=no_value) == (True, False, None, None, None, None, 7)
    with pytest.raises(TypeError, match="^an index please$"):
        s.converters(index_or=True)

    class Bad:
        def __bool__(self):
            raise KeyError("no truth")

        def __index__(self):
            raise KeyError("no index")

    with pytest.raises(KeyError, match="no truth"):
        s.converters(Bad())
    with pytest.raises(KeyError, match="no index"):
        s.converters(int_from_index=Bad())


def index_messages(name, value):
    if name == "int":
        import numpy._core._multiarray_tests as m

        return m.argparse_example_function(value, 1)
    return None


@pytest.mark.parametrize("value", [1.5, "3", None, 2**31, -2**31 - 1, 2**64, 1j, [1]])
def test_int_messages(value):
    want = real_outcome(index_messages, "int", value)
    assert outcome(selftest().converters, True, True, value) == want


# ----------------------------------------------------------------------------------------
# PyArg_ParseTuple


def tofile(*args, **kwargs):
    return np.zeros(3).tofile(*args, **kwargs)  # noqa: F821


TUPLES = [
    ("frompyfunc", "numpy._core._multiarray_umath.frompyfunc",
     [((), {}), ((1,), {}), ((1, 2, 3, 4), {}), ((1, 2), {"nout": "a"}), ((1, 2), {"nout": 2**40}),
      ((1, 2, 1), {"nout": 2}), ((1,), {"func": 2}), ((1, 2, 3), {"nope": 2}), ((1, 2, 1.5), {}),
      ((), {"nin": 1}), ((1, 2, 3), {"nope": 2, "identity": 1})]),
    ("tofile", "np.zeros(3).tofile",
     [((), {}), (("f", 1), {}), (("f", "", "", 1), {}), (("f",), {"sep": None}), (("f",), {"sep": "a\0b"}),
      (("f",), {"nope": 1}), (("f",), {"sep": "", "file": 3}), (("f",), {"sep": b"x"}),
      (("f",), {"format": "\ud800"})]),
    ("format_longfloat", "numpy._core.multiarray.format_longfloat",
     [((), {}), ((1,), {}), ((1, 2, 3), {}), ((1, "a"), {}), ((1, 1.5), {}), ((1, None), {})]),
]
TUPLE_CALLS = [(ours, theirs, a, k) for ours, theirs, calls in TUPLES for a, k in calls]


def call_real(name, args, kwargs):
    return eval(name)(*args, **kwargs)


@pytest.mark.parametrize("ours, theirs, args, kwargs", TUPLE_CALLS)
def test_tuple_messages(ours, theirs, args, kwargs):
    want = real_outcome(call_real, theirs, args, kwargs)
    assert want[0] == "raises"
    assert outcome(getattr(selftest(), ours), *args, **kwargs) == want


def test_tuple_values():
    s = selftest()
    assert s.frompyfunc(1, nout=4, nin=2) == (1, 2, 4, None)
    assert s.frompyfunc(1, 2, 3, identity=5) == (1, 2, 3, 5)
    assert s.tofile(3, "\u00e4") == (3, "\u00e4", None)
    assert s.tofile(3, format="b", sep="") == (3, "", "b")
    # Unsigned units do not look for overflow.
    assert s.format_longfloat(None, 2**32 + 5) == (None, 5)
    n = s.Node(1)
    assert s.typed_and_none(n) == (n, None, None, None)
    assert s.typed_and_none(n, None, 4) == (n, None, 4, None)
    assert s.typed_and_none(n, "x", 1, "four") == (n, "x", 1, 4)
    with pytest.raises(TypeError, match="has no len"):
        s.typed_and_none(n, "x", 1, 2)
    with pytest.raises(TypeError, match=re.escape("typed_and_none() argument 1 must be _rustynumpy.Node, not int")):
        s.typed_and_none(1)
    assert s.other_units((1, -(2**62)), "a\0b", "u") == (1, -(2**62), b"a\0b", "u", True, 0.5, -1)
    assert s.other_units((1, 2), b"", "u", [], 1.5, 2**40) == (1, 2, b"", "u", False, 1.5, 2**40)
    for args in [(1, "a", "u"), ((1,), "a", "u"), ((1, 2), 3, "u"), ((1, 2), "a", b"u"), ((1, 2**63), "a", "u")]:
        with pytest.raises((TypeError, OverflowError)):
            s.other_units(*args)


def test_nested_sequences():
    """Python takes any sequence for `(...)`, which can make its items on the fly."""

    class Items:
        def __init__(self, *items):
            self.items = items

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            # Nobody else holds these.
            return self.items[i]()

    f = selftest().nested
    make = Items(lambda: ["new", "list"], lambda: "te" + str(len(make.items)) + "\u00e4" * 40)
    want = ["new", "list"], "te2" + "\u00e4" * 40, 7
    for _ in range(100):
        assert f(make, 7) == want
    item = object()
    assert f((item, "a")) == f([item, "a"]) == (item, "a", 0)
    parse = ctypes.pythonapi.PyArg_ParseTuple
    parse.argtypes = [ctypes.py_object, ctypes.c_char_p] + [ctypes.c_void_p] * 3
    variables = (ctypes.c_void_p * 3)()
    room = ctypes.addressof(variables)
    for args in [(3,), (b"ab",), (None, 1), ("a",), ("abc",), ((1,), 1), ([1, 2, 3],), (Items(),), ([1, 2],), ({1, 2},),
                 ([1, "a\0"],), (), ([1, "a"], "b"), ([1, "a"], 1, 2)]:
        # Python itself writes the message.
        want = outcome(parse, args, b"(Os)|i:nested", room, room + 8, room + 16)
        assert want[0] == "raises" and outcome(f, *args) == want
    with pytest.raises(ZeroDivisionError):
        f(Items(lambda: 1, lambda: 1 // 0))


# ----------------------------------------------------------------------------------------
# references


def test_no_references_are_lost():
    s = selftest()
    a, b, c = things = [object() for _ in range(3)]
    before = [sys.getrefcount(x) for x in things]
    for _ in range(1000):
        s.argmax(a, out=b, keepdims=c)
        s.frompyfunc(a, 1, 1, identity=b)
        s.tofile(a, "x")
        for bad in (lambda: s.argmax(a, b, axis=c), lambda: s.argmax(a, b, c, c), lambda: s.frompyfunc(a, b, c),
                    lambda: s.converters(a, b, c)):
            with pytest.raises(TypeError):
                bad()
    assert [sys.getrefcount(x) for x in things] == before


def test_all_ways_to_call():
    n = selftest().Node(3)
    assert n.fastcall_keywords(1, 2, x=3) == (n, (1, 2), {"x": 3})
    assert n.fastcall(1, 2) == (n, (1, 2))
    assert n.varargs_keywords(1, x=2) == (n, (1,), {"x": 2})
    assert n.varargs_keywords(1) == (n, (1,), None)
    assert n.varargs(1, 2) == (n, (1, 2))
    assert n(1, 2, x=3, y=4) == (n, 2, ["x", "y"])
    assert n(*range(50)) == (n, 50, [])
    for name, args in itertools.product(["children", "add"], [(1, 2), (1, 2, 3)]):
        with pytest.raises(TypeError):
            getattr(n, name)(*args)
    with pytest.raises(TypeError, match="takes no keyword arguments"):
        n.fastcall(x=1)
