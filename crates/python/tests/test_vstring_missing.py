"""Which values become missing elements of a `StringDType` (`na_eq_cmp`)."""

import pytest
from conftest import same_each


def store(t, na, coerce):
    class Seven:
        """Equal to numbers, and not to itself, like NaN."""

        def __eq__(self, other):
            return isinstance(other, (int, float)) and other == 7

        def __hash__(self):
            return 7

        def __str__(self):
            return "seven"

        __repr__ = __str__

    class Silent:
        """Cannot be compared with numbers."""

        def __eq__(self, other):
            if not isinstance(other, Silent):
                raise RuntimeError("no")
            return True

        def __hash__(self):
            return 7

        def __str__(self):
            return "silent"

        __repr__ = __str__

    na = eval(na, {"np": np, "Seven": Seven, "Silent": Silent})
    dtype = np.dtypes.StringDType(na_object=na, coerce=coerce)

    def through(function):
        a = np.zeros(2, dtype)
        function(a)
        return repr(a.tolist())

    def item(a, v):
        a[0] = v

    def assign(a, v):
        a[:] = v

    numbers = [5, 5.0, True, 7, 7.0, 1.5, 1 + 2j, np.int64(5), np.int8(7), np.float32(1.5)]
    numbers += [np.nan, np.float64("nan"), np.float32("nan"), np.float16(7), np.complex64(1 + 2j), np.float64(7)]
    texts = ["x", "", b"b", np.str_("x"), np.bytes_(b"b")]
    for v in numbers + texts:
        t(lambda: repr(np.array([v, "y"], dtype).tolist()))
        t(lambda: repr(np.array(v, dtype).tolist()))
        t(lambda: repr(np.full(2, v, dtype).tolist()))
        t(lambda: repr(np.array([v]).astype(dtype).tolist()))
        t(lambda: through(lambda a: item(a, v)))
        t(lambda: through(lambda a: assign(a, v)))
        t(lambda: through(lambda a: a.fill(v)))
        t(lambda: through(lambda a: np.copyto(a, v, casting="unsafe")))


@pytest.mark.parametrize("coerce", [True, False])
@pytest.mark.parametrize(
    "na", ["5", "5.0", "True", "np.nan", "'x'", "''", "b'b'", "2**70", "np.float32(1.5)", "np.float32('nan')",
           "np.float64('nan')", "1 + 2j", "Seven()", "Silent()"],
)
def test_values(na, coerce):
    same_each(store, na, coerce)


def store_converted(t, na):
    """The same with values that become objects on the way."""
    dtype = np.dtypes.StringDType(na_object=eval(na))
    for v in (5, True, 2**70, 1.5, np.float32(1.5), "x", b"b"):
        t(lambda: repr(np.maximum.reduce(np.zeros(2, dtype), initial=v)))
        t(lambda: repr(np.array([v], object).astype(dtype).tolist()))
        t(lambda: repr(np.full(2, v, dtype).tolist()))


@pytest.mark.parametrize("na", ["5", "2**70", "1.5", "None", "'x'", "b'b'"])
def test_converted_values(na):
    same_each(store_converted, na, late="F-object")
