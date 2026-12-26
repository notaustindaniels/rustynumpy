"""`np._array_converter` (`array_converter.c`)."""

import pytest
from conftest import same_each


def converter(t, i):
    from numpy._core._multiarray_umath import _array_converter

    class Sub(np.ndarray):
        pass

    class Wraps:
        __array_priority__ = 5

        def __array__(self, dtype=None, copy=None):
            return np.arange(2.0)

        def __array_wrap__(self, arr, context=None, return_scalar=False):
            return ("wrapped", arr, context, return_scalar)

    class OldWrap(Wraps):
        def __array_wrap__(self, arr):
            return ("old", arr)

    sub = np.arange(3).view(Sub)
    args = [
        (1,), (1.5, 2), (1, 2j), (True,), (True, 1), (np.array(5),), (np.array([1, 2], "f4"), 1.5),
        (np.array([1, 2], "i1"), 1), (np.array([1, 2], "i1"), 1.5), ([1, 2], 3), ("a",), (b"ab", 1),
        (sub, 1), (sub, np.zeros(2)), (Wraps(),), (Wraps(), sub), (OldWrap(),), (2**64,), (2**63,), (None,),
        (np.array("abc"), np.array("abcdef")), (np.array("abc"), 5), (np.array([1], ">i4"),),
        (np.array([1], ">i4"), np.array([1], ">i4")), (np.array([1], "M8[s]"), np.array([1], "M8[ms]")),
        (np.array([1], "M8[s]"), 1.5), (np.array([1], "f4")[0], 2),
    ][i]
    c = _array_converter(*args)
    t(lambda: (len(c), c.scalar_input))
    t(lambda: [c[i] for i in range(len(c))])
    for k in ({}, dict(subok=False), dict(pyscalars="convert"), dict(pyscalars="preserve"),
              dict(pyscalars="convert_if_no_array")):
        t(lambda: c.as_arrays(**k))
    for a in ((), ("f4",), ("S",), ("M8",), (None, True), (np.dtypes.Int8DType,), ("f4", True)):
        t(lambda: c.result_type(*a))
    for o in (np.array(5.0), np.array([1.0]), 5, [1, 2]):
        for k in ({}, dict(to_scalar=True), dict(to_scalar=False), dict(to_scalar=None)):
            t(lambda: c.wrap(o, **k))


@pytest.mark.parametrize("i", range(27))
def test_converter(i):
    same_each(converter, i)


def errors(t):
    from numpy._core._multiarray_umath import _array_converter as C

    c = C(1, 2)
    t(lambda: len(C()))
    t(lambda: C().as_arrays())
    t(lambda: C(a=1))
    t(lambda: C(*[1] * 65))
    t(lambda: len(C(*[1] * 64)))
    t(lambda: C([1, [2, 3]]))
    for i in (2, -1, -3, "a"):
        t(lambda: c[i])
    t(lambda: c.as_arrays(pyscalars="x"))
    t(lambda: c.as_arrays(pyscalars=5))
    t(lambda: c.as_arrays(1))
    t(lambda: c.wrap())
    t(lambda: c.wrap(1, to_scalar="a"))
    t(lambda: c.result_type(1, 2, 3))
    t(lambda: c.result_type(extra_dtype="zz"))
    t(lambda: list(c))
    t(lambda: hasattr(c, "__dict__"))
    t(lambda: [x.__name__ for x in C.__mro__])
    t(lambda: type("X", (C,), {}))


def test_errors():
    same_each(errors)


def test_references():
    import sys

    from conftest import np as namespace

    np = namespace()
    from numpy._core._multiarray_umath import _array_converter

    a = np.arange(3)
    before = sys.getrefcount(a)
    for _ in range(100):
        c = _array_converter(a, 1, [a, a])
        c.as_arrays(), c.result_type(), c.wrap(a)
        del c
    assert sys.getrefcount(a) == before


def only_an_extra_dtype(t):
    """Texts without a size and dates without a unit stand for their class."""
    from numpy._core._multiarray_umath import _array_converter

    for extra in ("U", "S", "V", "M8", "m8", "T", "U3", "S0", "M8[D]", "V4", "i4", ">f8", "(2,)i4", "O"):
        t(lambda: _array_converter().result_type(np.dtype(extra)))
        t(lambda: _array_converter().result_type(type(np.dtype(extra))))
        t(lambda: _array_converter(np.array(["ab"])).result_type(np.dtype(extra)))
        t(lambda: _array_converter(1, 2.5).result_type(np.dtype(extra)))
    t(lambda: _array_converter().result_type(ensure_inexact=True))


def test_only_an_extra_dtype():
    same_each(only_an_extra_dtype, late="F-object, W-datetime and W-vstring")
