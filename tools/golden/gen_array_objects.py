"""Golden cases for arrays of objects: parts and resizing."""

from golden import *  # noqa: F403  (must come before numpy)
import numpy as np

g = Golden("core", "array_objects", duplicates="skip")


def part(f):
    def call(a):
        r = f(a)
        return r, r.flags.num & 0x507

    return call


values = [1, -(2**70), 2.5, 1 + 2j, complex("nan"), "text", b"bytes", None, True, [1, 2j], (3,), 0.0]
a = np.empty(12, object)
a[:] = values
for x in (a, a.reshape(3, 4), a.reshape(3, 4, order="F"), a.reshape(3, 4)[::-1, ::2], a[:0], a.reshape(2, 3, 2).T):
    g.case("real", part(np.real), x)
    g.case("imag", part(np.imag), x)
g.case("imag", part(np.imag), np.array([(1, 2.5, "x")] * 3, [("a", "O"), ("b", "f8"), ("c", "O", (2,))]))


def set_real(a, value):
    a.real = value


def set_imag(a, value):
    a.imag = value



# What needs no objects of its own, neither attributes nor zeros.
plain = Golden("core", "array_references", duplicates="skip")
plain.case("set_real", set_real, a, 1, mutates=0)
plain.case("set_imag", set_imag, a, 1, mutates=0)


def resize(a, shape):
    a = np.array(a, order="K")
    a.resize(shape, refcheck=False)
    return a


for x in (
    np.array([1, "a", None, 2.5], object), np.array([[1, 2], [3, "b"]], object, order="F"),
    np.array(["abc", "a text of more than fifteen bytes", ""], np.dtypes.StringDType()),
    np.array([(1, 2.5, "x"), (None, 3.5, 4)], [("a", "O"), ("b", "f8"), ("c", "O")]),
):
    for shape in ((2,), (6,), (3, 3), (0,), (), (2, 2)):
        grows = x.dtype.hasobject and x.dtype.char != "T" and np.prod(shape) > x.size
        (g if grows else plain).case("resize", resize, x, shape)
g.save()
plain.save()
