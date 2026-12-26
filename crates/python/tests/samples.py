"""Objects that can be converted to arrays, or not, for tests that run with both libraries."""

import array
import ctypes
import datetime
import decimal
import fractions


def classes(np, calls):
    """Classes of array-likes and sequences. `calls` gets the arguments of `__array__`."""

    class Plain:
        def __str__(self):
            return "plain"

        __repr__ = __str__

    class Gives(Plain):
        def __init__(self, result):
            self.result = result

        def __array__(self, dtype=None, copy=None):
            calls.append((dtype, copy))
            return self.result

    class NoArguments(Plain):
        def __array__(self):
            calls.append(())
            return np.array([1, 2])

    class NoCopy(Plain):
        def __array__(self, dtype=None):
            calls.append((dtype,))
            return np.array([1, 2], dtype)

    class Obeys(Plain):
        def __array__(self, dtype=None, copy=None):
            calls.append((dtype, copy))
            return np.arange(3, dtype=dtype)

    class AnyArguments(Plain):
        def __array__(self, *args, **kwargs):
            calls.append((args, kwargs))
            return np.arange(3)

    class Subclass(Plain):
        def __array__(self, dtype=None, *, copy=None):
            class Q(np.ndarray):
                pass

            return np.arange(3).view(Q)

    class Raises(Plain):
        def __init__(self, error):
            self.error = error

        def __array__(self, dtype=None, copy=None):
            raise self.error

    class Seq(Plain):
        def __init__(self, n, item=lambda i: i):
            self.n, self.item = n, item

        def __len__(self):
            return self.n

        def __getitem__(self, i):
            if i >= self.n:
                raise IndexError
            return self.item(i)

    class NoLength(Seq):
        def __len__(self):
            raise ValueError("len")

    class NoItems(Seq):
        def __getitem__(self, i):
            raise self.item

    return {k: v for k, v in locals().items() if isinstance(v, type)}


def nested(depth):
    """`[[[1]]]`"""
    x = [1]
    for _ in range(depth):
        x = [x]
    return x


def objects(np, calls):
    """All kinds of objects. The text of each is the same in every run."""
    C = classes(np, calls)
    Plain, Gives, NoArguments, NoCopy = C["Plain"], C["Gives"], C["NoArguments"], C["NoCopy"]
    Seq, NoLength, NoItems, Raises = C["Seq"], C["NoLength"], C["NoItems"], C["Raises"]
    date, Fraction = datetime.date(2020, 1, 1), fractions.Fraction
    return [
        1, 1.5, 1j, True, None, "abc", b"ab", "", b"", 2**63, 2**64, -(2**63) - 1,
        [], [[]], [[], []], [[], [1]], [1, 2], [1, 2.5], [1, 2j], [1, True], [True, False],
        [1, "a"], ["a", b"b"], ["a", 1.5], [1.5, "abc"], [None, 1],
        [[1, 2], [3, 4]], [[1, 2], [3]], [[1, 2], 3], [1, [2, 3]],
        [[[1, 2], [3, 4]], [[5, 6], [7]]], (1, 2), ((1, 2), (3, 4)), range(5), [range(2), range(2)],
        {1}, {"a": 1}, bytearray(b"abc"), memoryview(b"abcd").cast("i"), array.array("d", [1, 2]),
        (ctypes.c_int * 3)(1, 2, 3), Plain, Plain(),
        Gives(np.array([1, 2])), Gives(5), Gives([1, 2]), Gives(None), NoArguments(), NoCopy(),
        [NoArguments(), NoArguments()], [NoArguments(), [1, 2]], [NoArguments(), [1, 2, 3]],
        Seq(3), Seq(0), NoLength(3), NoItems(3, ValueError("get")), NoItems(3, KeyError("get")),
        [Seq(2), Seq(2)], [NoItems(2, ValueError("get")), 1],
        date, [date], datetime.datetime(2020, 1, 1, 2), datetime.timedelta(5),
        decimal.Decimal(3), [Fraction(1, 2)], object, int, Ellipsis, NotImplemented, slice(1, 2),
        np.zeros(2), np.zeros((2, 2), order="F"), [np.zeros(2), np.zeros(2)],
        [np.zeros(2), np.zeros(3)], [np.zeros((2, 1)), np.zeros((2, 2))], [np.zeros(()), 1],
        [np.zeros((0,)), []], [np.array(5), np.array([1])],
        [2**63, -1], [2**63, 1], [2**64, 1], [1, 2**64, 1.5], [1 << 100, "a"], [1.5] * 3 + [2],
        ["a", "bcd"], [b"a", b"bcd"], [[1, 2], ["a", "b"]], [1, None, "a"], [complex(1, 2), 2**70],
        "\xe9\u20ac", ["\xe9", "abc"], [(1, 2), (3, 4)], [(1, 2), [3, 4]], [(1, 2), (3,)],
        Raises(ValueError("bad")), Raises(TypeError("bad")), [Raises(ValueError("bad"))],
        np.dtype("i4"), [[1], [2.5], [3j]], [[1, 2], (3, 4), range(2)], [b"ab", bytearray(b"cd")],
        [memoryview(b"ab"), memoryview(b"cd")], np.array([1, 2], dtype=">i4"),
        nested(70), nested(63), nested(5),
        # NumPy's own scalars
        np.array([1, 2], "f4")[0], [np.array([1], "f4")[0], 2.0], np.array(["ab"])[0],
        np.array([(1, 2)], "i4,f8")[0], [np.array([(1, 2)], "i4,f8")[0]] * 2,
        np.array([b"ab"], "V2")[0], np.array([5], "M8[D]")[0], [np.array([5], "m8[s]")[0], 3],
    ]
