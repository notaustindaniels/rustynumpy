"""`dtype.__setstate__` would give the memory of existing arrays and scalars another meaning."""

import warnings

import rustynumpy as np

warnings.simplefilter("ignore")

STATES = {
    "larger": (3, "|", None, None, None, 1_000_000, 1, 0),
    "large field": np.dtype([("a", "S1000")]).__reduce__()[2],
    "object": np.dtype([("a", "O")]).__reduce__()[2],
    "object without its flags": (3, "|", None, ("a",), {"a": (np.dtype("O"), 0)}, 8, 1, 0),
    "string": (3, "|", None, ("a",), {"a": (np.dtypes.StringDType(), 0)}, 16, 8, 63),
    "sub-array": (3, "|", (np.dtype("i8"), (1000,)), None, None, 8000, 8, 0),
}
USERS = {
    "array": lambda: np.array([b"AAAAAAAA"] * 3, "V8"),
    "fields": lambda: np.ones(3, [("a", "i8")]),
    "text": lambda: np.array([b"AAAAAAAA"] * 3),
    "view": lambda: np.arange(3).view(np.dtype("V8", False, True)),
    "scalar": lambda: np.void(b"AAAAAAAA"),
    "element": lambda: np.ones(3, [("a", "i8")])[1],
    "empty": lambda: np.empty((0, 3), [("a", "i8")]),
}
for user, make in USERS.items():
    for name, state in STATES.items():
        x = make()
        before = x.tobytes(), x.nbytes, x.itemsize
        try:
            x.dtype.__setstate__(state)
        except (TypeError, ValueError):
            pass
        assert (x.tobytes(), x.nbytes, x.itemsize) == before, (user, name)
        x.tolist(), repr(x), x.copy()


# The same while elements are being written.
class Value:
    def __index__(self):
        for state in STATES.values():
            try:
                dtype.__setstate__(state)
            except (TypeError, ValueError):
                pass
        return 3

    def __bytes__(self):
        self.__index__()
        return b"abc"

    __str__ = lambda self: self.__bytes__().decode()


dtype = np.dtype("S3", False, True)
a = np.zeros(3, dtype)
a.fill(Value())
assert a.nbytes == 9 and a.tolist() == [b"abc"] * 3, a.nbytes

dtype = np.dtype("S3", False, True)
widths = np.empty(3, object)
widths[:] = [Value(), Value(), Value()]
try:
    result = np._core.multiarray._vec_string(np.array([b"a", b"b", b"c"]), dtype, "ljust", (widths,))
except (TypeError, ValueError):
    pass
else:
    assert result.nbytes == 9 and result.tolist() == [b"a  ", b"b  ", b"c  "], result

dtype = np.dtype("S3", False, True)
a = np.array([Value(), Value()], dtype)
assert a.nbytes == 2 * a.itemsize

# New dtypes can still get a state, which is how they are unpickled.
dtype = np.dtype("V8", False, True)
dtype.__setstate__(np.dtype([("a", "i8")]).__reduce__()[2])
assert np.ones(2, dtype)["a"].tolist() == [1, 1]
print("ok")
