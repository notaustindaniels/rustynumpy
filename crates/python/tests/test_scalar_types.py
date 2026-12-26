"""The types of NumPy's scalars: their tree, names, sizes and attributes."""

import pytest

from conftest import lines, np, real, same, same_line

ABSTRACT = "generic number integer signedinteger unsignedinteger inexact floating complexfloating flexible character".split()
CONCRETE = """bool int8 uint8 int16 uint16 int32 uint32 int64 uint64 longlong ulonglong float16 float32 float64
longdouble complex64 complex128 clongdouble object_ bytes_ str_ void datetime64 timedelta64""".split()


@pytest.mark.parametrize("name", ABSTRACT + CONCRETE)
def test_type(name):
    def facts(name):
        t = getattr(np, name)
        flags = {bit: bool(t.__flags__ & 1 << bit) for bit in (7, 8, 9, 10, 14, 24, 25, 26, 27, 28, 29, 30, 31)}
        known = sorted(k for k in vars(t) if k != "__complex__" or name != "complex128")
        return (
            [c.__name__ for c in t.__mro__],
            [c.__name__ for c in t.__bases__],
            t.__base__.__name__,
            (t.__name__, t.__qualname__, t.__module__, repr(t)),
            flags,
            # The memory of `longdouble` and of `void`, which nothing in Python looks into, is ours.
            None if "longdouble" in name or name == "void" else (t.__basicsize__, t.__itemsize__),
            t.__dictoffset__,
            t.__weakrefoffset__,
            known,
        )

    same(facts, name)


@pytest.mark.parametrize("name", ABSTRACT + CONCRETE)
def test_descriptors(name):
    def descriptors(name):
        found = []
        for key, value in sorted(vars(getattr(np, name)).items()):
            if key not in ("__doc__", "__module__"):
                found.append((key, type(value).__name__, getattr(value, "__text_signature__", None)))
        return found

    same(descriptors, name)


@lines(r"""
np.generic()
np.number(1)
np.floating()
np.flexible()
class A(np.flexible): pass;; A
class A(np.character): pass;; A()
class A(np.generic): pass;; A()
class A(np.floating): pass;; A()
class A(np.float64): x=5;; A(2).x, A(2)+1, type(A(2)+1).__name__, A(2)
class A(np.int8): x=5;; A(2).x, A(2)+1, type(A(2)+1).__name__, repr(A(2)), str(A(2))
np.float64.x = 5
np.int8.__add__ = 5
del np.int8.__add__
issubclass(np.float64, float), issubclass(np.complex128, complex), issubclass(np.str_, str), issubclass(np.bytes_, bytes)
issubclass(np.int64, int), issubclass(np.bool, int), issubclass(np.timedelta64, np.signedinteger)
np.number[int], np.number.__class_getitem__(int), np.float64[int], np.int8[float]
np.complexfloating[int, float], np.complex64[int, float], np.complex64[int]
np.complexfloating[int, float, str]
np.complexfloating[()]
np.complex128[int]
np.float64[int, str]
np.float64[()]
np.number[int,]
np.number[int, int]
np.bool[int]
np.datetime64[int]
np.timedelta64[int]
np.str_[int]
np.generic[int]
np.integer[int], np.floating[int], np.inexact[int]
np.True_ is np.bool(1), np.False_ is np.bool(0), np.True_ is np.bool(True), type(np.True_).__name__
np.bool.__name__, np.long is np.int64, np.intp is np.int64, np.byte is np.int8, np.cfloat if hasattr(np, 'cfloat') else None
import pickle;; [pickle.loads(pickle.dumps(t)) is t for t in (np.float64, np.bool, np.str_, np.generic, np.void)]
import numbers;; [isinstance(np.int8(1), numbers.Integral), isinstance(np.float32(1), numbers.Real), isinstance(np.complex64(1), numbers.Complex), isinstance(np.bool(1), numbers.Integral)]
import weakref;; weakref.ref(np.float64(1))
np.float64(1).x = 5
np.int8(1).__dict__
""")
def test_class(line, late):
    same_line(line, late)


def test_docstrings():
    """`add_newdoc` finds everything it wants to describe."""
    names = [n for n in ABSTRACT + CONCRETE]
    source = f"{{n: (getattr(np, n).__doc__ or '')[:60] for n in {names}}}"
    numpy = np()
    assert {n: (getattr(numpy, n).__doc__ or "")[:60] for n in names} == real(source)


def test_import_is_silent():
    """NumPy's Python files warn if they document types that are not static."""
    import subprocess, sys
    from conftest import package

    code = f"import sys; sys.path.insert(0, {str(package().parent)!r}); import numpy"
    done = subprocess.run([sys.executable, "-W", "error", "-c", code], capture_output=True, text=True)
    assert (done.returncode, done.stderr) == (0, "")
