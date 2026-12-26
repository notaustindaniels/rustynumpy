"""The checks of numpy.testing: NumPy's own tests, cases for each rule of the messages, and random
arrays. Cases with objects and times have their own files. Needs pytest."""

import collections
import inspect


import golden
import numpy as np

import pytest
from numpy.dtypes import StringDType
from numpy.testing import _private

utils = _private.utils
files = {
    kind: golden.Golden("lib", f"testing{kind}", duplicates="skip")
    for kind in ("", "_random", "_objects", "_times", "_vstrings")
}
skipped = collections.Counter()

# How many arguments the replay expects without a name.
PLAIN = {
    "assert_": 2, "build_err_msg": 2, "print_assert_equal": 3, "assert_equal": 2, "assert_almost_equal": 2,
    "assert_approx_equal": 2, "assert_array_equal": 2, "assert_array_almost_equal": 2,
    "assert_array_less": 2, "assert_allclose": 2, "assert_array_almost_equal_nulp": 3,
    "assert_array_max_ulp": 2, "nulp_diff": 2, "assert_string_equal": 2,
}  # fmt: skip
ARRAYS = ["assert_array_equal", "assert_array_almost_equal", "assert_array_less", "assert_allclose", "assert_array_compare"]
COMPARISONS = {
    "equal": lambda x, y: x == y,
    "less": lambda x, y: x < y,
    "greater_equal": lambda x, y: x >= y,
    "all": lambda x, y: (x == y).all(),
    "value": lambda x, y: golden_error(ValueError("not this value")),
    "empty": lambda x, y: golden_error(ValueError),
    "linalg": lambda x, y: golden_error(np.linalg.LinAlgError("singular")),
    "type": lambda x, y: golden_error(TypeError("not this type")),
    "index": lambda x, y: golden_error(IndexError("not this index")),
}


def golden_error(e):
    raise e


def kinds(v):
    """What the port needs for this argument."""
    if isinstance(v, dict):
        return set().union(*(kinds(x) for item in v.items() for x in item))
    if isinstance(v, (list, tuple)):
        found = set().union(*map(kinds, v))
        try:
            return found | kinds(np.asarray(v)) if v else found
        except (ValueError, TypeError, OverflowError):
            return found
    if isinstance(v, (np.ndarray, np.generic, np.dtype)):
        dt = v if isinstance(v, np.dtype) else v.dtype
        fields = str(dt.descr) if dt.names else ""
        if dt.hasobject and not isinstance(dt, StringDType):
            return {"_objects"}
        if dt.kind in "mM" or "M8" in fields or "m8" in fields:
            return {"_times"}
        return {"_vstrings"} if isinstance(dt, StringDType) else set()
    if type(v) is int and not -(2**63) <= v < 2**64:
        return {"_objects"}
    return set()


def leaves(v):
    """All that is no container, and dicts."""
    if isinstance(v, dict):
        yield v
        v = [x for item in v.items() for x in item]
    if isinstance(v, (list, tuple)):
        for x in v:
            yield from leaves(x)
    else:
        yield v


def fits(v):
    """Can it be recorded, and does it not need the digits of a long double?"""
    if isinstance(v, dict):
        return all(fits(x) for item in v.items() for x in item)
    if isinstance(v, (list, tuple)):
        return type(v) in (list, tuple) and all(map(fits, v))
    if isinstance(v, (np.ndarray, np.generic)):
        plain = type(v) is np.ndarray or isinstance(v, np.generic)
        return plain and v.dtype.char not in "gG" and v.size < 3000
    return v is None or type(v) in (bool, int, float, complex, str, bytes) or isinstance(v, np.dtype)


def without_frames(message):
    """The port has no lines of Python code to show in a traceback."""
    head, sep, rest = message.partition("Traceback (most recent call last):\n")
    if not sep:
        return message
    lines = rest.split("\n")
    first = next(i for i, line in enumerate(lines) if line and not line.startswith("  "))
    return head + sep + "\n".join(lines[first:])


def quiet(fn):
    """The call without the lines of tracebacks."""

    def call(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except UnicodeDecodeError as e:
            # Python fails to create this error again in the constructor of scalars.
            raise golden.Unencodable("bytes that are not ASCII") from e
        except TypeError as e:
            if "function takes exactly 5 arguments" in str(e):
                raise golden.Unencodable("bytes that are not ASCII") from e
            raise
        except ValueError as e:
            raise type(e)(without_frames(str(e))) from None

    return call


def fresh(v):
    """Python does not compare an element with itself, so that every NaN has to be a new one."""
    if isinstance(v, dict):
        return {k: fresh(x) for k, x in v.items()}
    if type(v) in (list, tuple):
        return type(v)(map(fresh, v))
    return float("nan") if type(v) is float and v != v else v


def record(name, fn, *args, topic="", **kwargs):
    if name == "print_assert_equal":
        args = [args[0], *map(fresh, args[1:])]
    if name in PLAIN:
        try:
            given = inspect.signature(fn).bind(*args, **kwargs)
        except TypeError:
            skipped[name] += 1
            return
        values = list(given.arguments.items())
        args = [v for _, v in values[: PLAIN[name]]]
        kwargs = dict(values[PLAIN[name] :])
    if not all(map(fits, args)) or not all(map(fits, kwargs.values())):
        skipped[name] += 1
        return
    needs = set().union(*map(kinds, args), *map(kinds, kwargs.values()))
    # Next to NumPy's values these become elements of object arrays.
    found = list(leaves(list(args)))
    if any(isinstance(v, (np.generic, np.ndarray)) for v in found) and any(
        v is None or isinstance(v, (dict, np.dtype)) for v in found
    ):
        needs.add("_objects")
    if any(v is None for v in args) and (
        any(isinstance(v, (list, tuple)) for v in args) or name in ARRAYS
    ):
        needs.add("_objects")
    # Cases with times or strings may also have objects, but not the other way round.
    for kind in ("_times", "_vstrings", "_objects"):
        if kind in needs:
            topic = kind
            break
    try:
        files[topic].case(name, quiet(fn), *args, **kwargs)
    except (golden.Unencodable, TypeError) as e:
        skipped[f"{name}: {e}"] += 1


def compare(name, x, y, **kwargs):
    def call(name, x, y, **kwargs):
        return utils.assert_array_compare(COMPARISONS[name], x, y, **kwargs)

    record("assert_array_compare", call, name, x, y, **kwargs)


def numpy_tests():
    """NumPy's own tests with functions that record their calls."""
    active = False

    def recording(name, original):
        def call(*args, **kwargs):
            nonlocal active
            if not active:
                active = True
                try:
                    record(name, original, *args, **kwargs)
                finally:
                    active = False
            return original(*args, **kwargs)

        return call

    import numpy.testing.tests.test_utils as tests

    originals = {name: getattr(utils, name) for name in PLAIN}
    for name, original in originals.items():
        if name != "assert_":
            setattr(tests, name, recording(name, original))
    # The class that finds no unraisable exceptions works with the garbage collector only.
    if pytest.main(["-q", "-p", "no:cacheprovider", tests.__file__, "--tb=line", "--no-header", "--import-mode=importlib"]):
        raise SystemExit("NumPy's tests fail")
    for name, original in originals.items():
        setattr(tests, name, original)


nan, inf = np.nan, np.inf
f8 = np.float64
ALL = [name for name in PLAIN if name.startswith("assert_a") and "nulp" not in name and "ulp" not in name]


def check(names, *args, **kwargs):
    for name in names:
        record(name, getattr(utils, name), *args, **kwargs)


def messages():
    build = utils.build_err_msg
    a, b = np.array([1.00001, 2.00002, 3.00003]), np.array([1.00002, 2.00003, 3.00004])
    for err_msg in ("", "There is a mismatch", "two\nlines", "x" * 52, "x" * 53, "x" * 54, "é" * 53, "\n"):
        record("build_err_msg", build, [a, b], err_msg)
        record("build_err_msg", build, [1, 2], err_msg, verbose=False)
    record("build_err_msg", build, [a, b], "", header="", names=("FOO", "BAR"))
    record("build_err_msg", build, [a, b], "m", header="H", names=("FOO", "BAR"), precision=2)
    record("build_err_msg", build, [a, b], "m", precision=None)
    record("build_err_msg", build, [a], "m", names=("x",))
    record("build_err_msg", build, [], "m")
    record("build_err_msg", build, [1, 2, 3], "m")
    record("build_err_msg", build, [1, 2, 3], "m", verbose=False)
    record("build_err_msg", build, [1, 2, 3], "m", names=("a", "b", "c", "d"))
    record("build_err_msg", build, [np.arange(48.0).reshape(12, 4), np.arange(16).reshape(4, 4)], "")
    record("build_err_msg", build, [np.arange(20000), np.zeros((3, 3))], "")
    for v in VALUES:
        record("build_err_msg", build, [v], "")
    record("assert_", utils.assert_, True, "x")
    record("assert_", utils.assert_, False, "x")
    record("assert_", utils.assert_, False, "")


REC = np.dtype([("a", "i4"), ("b", "f8")])
VALUES = [
    None, True, False, 0, 1, -1, 5, 0.0, -0.0, 1.0, 1.5, nan, inf, -inf, 1 + 0j, 1j, complex(nan, 1), complex(0.0, -0.0),
    2**63, 2**64, -(2**70), 2.0**70, 2**53 + 1, 2.0**53, "", "a", "b", "1", "a'b", b"", b"a", b"1", 1e-300,
    np.True_, np.False_, np.int8(1), np.int8(0), np.uint8(255), np.int32(-1), np.int64(1), np.uint64(2**64 - 1),
    np.float16(1.5), np.float32(1.5), np.float32(0.1), np.float32(-0.0), f8(1.5), f8(nan), np.float32(nan), f8(inf), f8(0.0),
    np.complex64(1 + 1j), np.complex128(1), np.complex128(complex(nan, 0)), np.str_("a"), np.str_("1"), np.bytes_(b"a"),
    np.array((1, 2.0), REC)[()], np.array((1, 3.0), REC)[()], np.void(b"abc"),
    np.dtype("i4"), np.dtype(">i4"), np.dtype("f8"), np.dtype(REC), "i4", "float64",
    [], (), [1], (1,), [1, 2], (1, 2), [1, 3], [nan], [1.0, nan], [[1, 2], [3, 4]], [[1], [2, 3]], [1j], ["a", "b"], [None], [0.0], [-0.0],
    [1, "a", None], (1, [2, (3,)]),
    {}, {"a": 1}, {"a": 2}, {"b": 1}, {"a": 1, "b": [1, 2]}, {"b": [1, 2], "a": 1}, {"b": [1, 3], "a": 1}, {1: "x"}, {1.0: "x"}, {"a": {"b": nan}},
    np.array(1), np.array(1.5), np.array(nan), np.array(1j), np.array("a"), np.array([1, 2]), np.array([1, 3]), np.array([1.0, nan]),
    np.array([], int), np.array(["a", "b"]), np.array([(1, 2.0), (3, 4.0)], REC), np.array([1, 2], ">i4"), np.array([True, False]),
    np.datetime64("NaT"), np.datetime64("NaT", "s"), np.timedelta64("NaT"), np.datetime64("2000-01-01"), np.datetime64("2000-01-02"),
    np.timedelta64(1, "D"), np.timedelta64(24, "h"), np.timedelta64(0), np.timedelta64(1), np.array(["2000-01-01"], "M8[D]"),
    np.array([1, 2], object), np.array([None, "a"], object), np.array([1.5, nan], object), np.array(1, object), np.array(2**70),
]  # fmt: skip


def objects():
    """`assert_equal` and its relatives for all pairs of values."""
    for i, x in enumerate(VALUES):
        for j, y in enumerate(VALUES):
            check(["assert_equal"], x, y)
            if not isinstance(x, (dict, np.dtype)) and not isinstance(y, (dict, np.dtype)):
                check(["assert_almost_equal"], x, y)
            if (i + j) % 4 == 0:
                record("print_assert_equal", utils.print_assert_equal, "Test", x, y)
        check(["assert_approx_equal"], x, 1)
        check(["assert_approx_equal"], 1.5, x)
    check(["assert_equal"], [1, [2, 3]], [1, [2, 4]], "message")
    check(["assert_equal"], {"a": [1, {"b": 2}]}, {"a": [1, {"b": 3}]}, "message", verbose=False)
    check(["assert_equal"], [np.arange(3), 2], [np.arange(3), 3], strict=True)
    check(["assert_equal"], [np.ones(3)], [np.float32(1)], strict=True)
    check(["assert_equal"], np.ones(3), np.ones(3, "f4"), "m", False, strict=True)
    check(["assert_equal"], np.ones(3), 1, strict=True)
    check(["assert_equal"], (1, 2, 3), (1, 2))
    long, texts = np.dtype([("a" * 20, "i4"), ("b" * 12, "i8")]), np.array([["i4", "x"], ["i8", "y"]])
    for x in (long, np.dtype("i4"), {"a": "x" * 60}, {"a": "x" * 45}, {"a": np.arange(30)}):
        for y in (texts, np.arange(9.0), np.array(1.5), np.array([None, 1, "i4"], object), np.zeros(0)):
            check(["assert_equal"], x, y)
            check(["assert_equal"], y, x, "message", strict=True)
            check(["assert_equal"], x, y, verbose=False, strict=True)
    check(["assert_equal"], (1, 2, 3), (1, 2), "message", False)
    check(["assert_equal"], 1.0, 2.0, "message", False)

    for x, y in [
        (1.0, 1.0 + 1e-7), (1.0, 1.0 + 1.5e-7), (1.0, 1.0 + 1.6e-7), (0.123, 0.12), (nan, 1.0), (inf, -inf), (1e308, -1e308), (inf, 1),
        (np.float32(1), 1.0000001), (np.float16(1), np.float16(1.01)), (np.int8(-128), np.int8(127)), (np.uint8(0), np.uint8(1)), (3, 10**400),
        (1 + 1j, 1 + 1.0000001j), (complex(1, nan), complex(1, nan)), (complex(inf, 0), complex(inf, 1)), (np.True_, np.True_), (True, np.False_),
        (np.uint8(3), True), (np.str_("a"), np.str_("a")), (np.str_("a"), 1.0), (f8(1), "a"), (f8(1), None), (np.void(b"a"), 1),
        ([1.0, 2.0], [1.0, 2.1]), ((1, 2), np.array([1, 2.00001])), ([1j, 2], [1, 2]), (np.arange(3.0), 1),
    ]:  # fmt: skip
        for decimal in (-400, -1, 0, 2, 7, 12, 400):
            check(["assert_almost_equal"], x, y, decimal=decimal)
        check(["assert_almost_equal"], x, y, 3, "message", False)
        check(["assert_almost_equal"], y, x, err_msg="message")
        for significant in (-1, 0, 1, 7, 16):
            check(["assert_approx_equal"], x, y, significant=significant)
        check(["assert_approx_equal"], x, y, 3, "message", False)
    for x, y in [
        (0.12345677777777e-20, 0.1234567e-20), (0.12345670e-20, 0.12345671e-20), (1e308, -1e308), (1.7e308, 1.7e308 / 1.1), (5e-324, 0.0), (0, 1e-320),
        ("1.5", " 1.5 "), ("1_0", 10), ("nan", nan), ("inf", inf), ("-inf", inf), ("a", 1), (b"1", 1), (b"x", 1), (1j, 1), (np.complex64(1), 1),
        (np.complex128(1 + 2j), 1), (np.array([1.0]), 1), (np.array(1.0), 1), ([1.0], 1), ((1,), 1), ({}, 1), (None, 1), (10**400, 1), (True, 1),
        (np.str_("2"), 2), (np.bytes_(b"2"), 2), (np.void(b"2"), 2), (np.array("2"), 3), (np.array(1j), 1), (np.dtype("i4"), 1),
    ]:  # fmt: skip
        check(["assert_approx_equal"], x, y)
        check(["assert_approx_equal"], y, x, significant=8)


def nested(rng, depth=0):
    choice = rng.integers(0, 14 if depth < 3 else 9)
    if choice > 8:
        items = [nested(rng, depth + 1) for _ in range(rng.integers(0, 6))]
        if choice < 11:
            return items
        if choice < 13:
            return tuple(items)
        keys = [word(rng), int(rng.integers(0, 50)), float(rng.normal()), (1, word(rng)), word(rng) + "k", None, b"k"]
        return {keys[i]: item for i, item in zip(rng.permutation(len(keys)), items)}
    return [
        lambda: int(rng.integers(-(10**9), 10**9)),
        lambda: float(rng.normal()),
        lambda: " ".join(word(rng) for _ in range(rng.integers(0, 25))),
        lambda: "\n".join(word(rng) * rng.integers(1, 20) for _ in range(rng.integers(0, 5))),
        lambda: bytes(rng.integers(0, 256, rng.integers(0, 60), "u1")),
        lambda: None,
        lambda: rng.normal(size=rng.integers(0, 12)),
        lambda: np.float32(rng.normal()),
        lambda: word(rng),
    ][choice]()


def word(rng):
    letters = list("abcdefgh'\"\\é\t漢") + [" "]
    return "".join(rng.choice(letters, rng.integers(1, 9)))


def pretty():
    """The layout of `print_assert_equal`."""
    rng = files["_random"].rng
    for _ in range(250):
        name, actual, desired = word(rng), nested(rng), nested(rng)
        try:
            record("print_assert_equal", utils.print_assert_equal, name, actual, desired, topic="_random")
            record("assert_equal", utils.assert_equal, actual, actual, topic="_random")
        except (TypeError, ValueError) as e:
            skipped[str(e)] += 1
    for n in range(70, 82):
        for v in ("x" * n, "x " * (n // 2), "x" * n + "\ny", b"y" * n, ["x" * n], ("x" * n,), {"k": "x" * n}, {"k": b"x" * n, "a": 1}, [1, "y" * n, "x " * 90], ["a " * 60 + "\nb"]):
            record("print_assert_equal", utils.print_assert_equal, "t", v, 1, topic="_random")


def strings():
    equal = utils.assert_string_equal
    words = ["a", "b", "ab", "foobar", "foobaz", "same line", "same lime", "tab\there", "tab\tthere", "", " ", "x" * 30, "x" * 29 + "y", "é漢", "- a", "+ a", "? a", "  a"]
    for x in words:
        for y in words:
            record("assert_string_equal", equal, x, y)
            record("assert_string_equal", equal, x + "\n", y + "\n")
            record("assert_string_equal", equal, f"first\n{x}\nlast", f"first\n{y}\nlast")
    for x, y in [(1, "a"), ("a", 1), (b"a", "a"), (None, "a"), ("a", None), (np.str_("a"), "a"), (np.str_("a"), np.str_("b")), (np.bytes_(b"a"), "a"), ([], "a"), (np.arange(2), "a"), (f8(1), "a")]:
        record("assert_string_equal", equal, x, y)
    for ends in ("\n", "\r\n", "\r", "\x0b", "\x1c", "\x85", "\u2028"):
        record("assert_string_equal", equal, f"a{ends}bcdefgh{ends}", f"a{ends}bcdeXgh{ends}")
        record("assert_string_equal", equal, f"a{ends}b", "a\nb")
    rng = files["_random"].rng
    for case in range(900):
        letters = "ab c\t" if case % 3 else "abcdefghij klm\t"
        lines = ["".join(rng.choice(list(letters), rng.integers(0, 14))) for _ in range(rng.integers(1, 9))]
        other = []
        for line in lines:
            action = rng.integers(0, 8)
            if action == 0:
                continue
            if action == 1:
                other.append("".join(rng.choice(list(letters), rng.integers(0, 14))))
            if action in (2, 3) and line:
                i = rng.integers(0, len(line))
                line = line[:i] + str(rng.choice(list(letters))) + line[i + (action == 2) :]
            other.append(line)
        end = "" if case % 5 == 0 else "\n"
        record("assert_string_equal", equal, "\n".join(lines) + end, "\n".join(other) + end, topic="_random")
    # Frequent characters and lines are ignored at first in long texts.
    for n in (199, 200, 260):
        line = "".join(rng.choice(list("abcdefghijklmnopqrstuvwxyz"), n))
        record("assert_string_equal", equal, line, line[:50] + "X" + line[51:120] + line[125:], topic="_random")
        record("assert_string_equal", equal, "ab" * (n // 2), "ab" * (n // 4) + "c" + "ab" * (n // 4), topic="_random")
    lines = [str(i % 7) for i in range(230)]
    record("assert_string_equal", equal, "\n".join(lines), "\n".join(lines[:100] + ["new"] + lines[101:]), topic="_random")


def arrays():
    """Shapes, dtypes, NaN and infinity in all checks of arrays."""
    S = np.array
    pairs = [
        (S([1, 2, 3]), S([1, 2, 4])), (S([1.0, 2, 3]), S([1.0, 2, 3])), (S([1.0, 2.5, 3]), 1), (1, S([1.0, 2.5, 3])), (S(1.0), S(2.0)), (S(1), 1), (S([1.0]), S(2.0)),
        (S([1, 2]), S([1, 2, 3])), (S([1, 2]), S([[1, 2], [1, 2]])), (S([]), S([])), (S([]), 1.0), (S([]), S([1.0])), (np.zeros((0, 3)), np.zeros((3, 0))),
        (S([nan, 1.0]), S([nan, 1.0])), (S([nan, 1.0]), S([nan, 2.0])), (S([nan, 1.0]), S([1.0, nan])), (S([nan, 1.0]), 1.0), (S([nan, nan]), nan), (nan, S([nan, 1.0])), (S(nan), S(nan)), (S([nan, nan]), S([nan, nan])),
        (S([inf, 1.0]), S([inf, 1.0])), (S([inf, 1.0]), S([-inf, 1.0])), (S([inf, 1.0]), S([1.0, inf])), (S([inf, inf]), inf), (inf, S([inf, -inf])), (S(inf), S(-inf)), (S([inf, nan, 3.0]), S([inf, nan, 4.0])), (S([inf, -inf]), S([inf, -inf])),
        (S([inf, 2.0, nan]), S([nan, 2.0, inf])), (S(inf), S([1.0, inf])), (S([complex(inf, nan), 1]), S([complex(nan, inf), 1])), (S([complex(inf, 0), 1]), S([complex(inf, 1), 1])), (S([1 + 1j, 2]), S([1 + 1j, 3j])),
        (S([1.0, 2.0]), S([0.0, 0.0])), (S([0.0, 1.0]), S([0.0, 0.0])), (S([0.0, 1.0]), S([1.0, 0.0])), (S([0.0]), S([-0.0])), (S([1e308, 1]), S([-1e308, 1])), (S([1e-320]), S([2e-320])), (S([1.0]), S([5e-324])),
        (S([1, 2], "u1"), S([2, 1], "u1")), (S([1, 2], "u1"), S([2, 1], "i4")), (S([1, 2], "i4"), S([2, 1], "u8")), (S(3, "u1"), S(4, "u1")), (S([3, 4], "u1"), S(4, "u1")), (S(4, "u4"), S([3, 4], "u4")),
        (S([-128], "i1"), S([127], "i1")), (S([-128], "i1"), S([0], "i1")), (S([1, 2], "u8"), S([2, 1], "i8")), (S([2**63], "u8"), S([-1], "i8")), (S([1], "u1"), S([1.5])), (S([1.5]), S([1], "u1")),
        (S([True, False]), S([True, True])), (S([True, False]), S([1, 1])), (S(True), S(False)), (S([True]), S([True])),
        (S(["a", "b"]), S(["a", "c"])), (S(["a", "b"]), "a"), (S(["a"]), S([1])), (S([b"a"]), S([b"b"])), (S(["1"]), S([1.0])), (S(["a "]), S(["a"])), (S("a"), S("b")), (S(["a", "b"]), S([b"a", b"b"])),
        (S([(1, 2.0), (3, 4.0)], REC), S([(1, 2.0), (3, 5.0)], REC)), (S([(1, nan)], REC), S([(1, nan)], REC)), (S([(1, 2.0)], REC), S([(1, 2.0)], [("a", "i4"), ("c", "f8")])), (S((1, 2.0), REC), S((1, 3.0), REC)), (S([(1, 2.0)], REC), 1),
        (S([b"ab"], "V2"), S([b"ac"], "V2")), (S([1, 2], ">i4"), S([1, 3], "<i4")), (S([1.5], ">f8"), S([1.5])), (S([1, 2], "f2"), S([1, 2.01], "f2")), (S([0.1], "f4"), S([0.1])), (S([0.1], "f4"), 0.1), (S([16777217]), S([16777216.0], "f4")),
        (np.arange(12).reshape(3, 4), np.arange(12).reshape(3, 4) * 2), (np.arange(12).reshape(3, 4), np.arange(12).reshape(3, 4).T.reshape(3, 4)), (np.arange(3000.0), np.arange(3000.0) + 1),
        (np.arange(24.0).reshape(2, 3, 4), np.where(np.arange(24.0) == 13, nan, np.arange(24.0)).reshape(2, 3, 4)), (np.arange(24.0).reshape(2, 3, 4), np.where(np.arange(24.0) == 13, 0, np.arange(24.0)).reshape(2, 3, 4)),
        (np.arange(6.0)[::-1], np.arange(6.0)), (np.zeros((1, 2)), np.ones((2, 1))), (S([[nan, 1.0, 2.0], [inf, 3.0, 4.0]]), S([[nan, 1.0, 2.5], [inf, 3.0, 5.0]])), (5, 5), (5, 6), (1.0, 1), ("a", "a"), ("a", "b"), (nan, nan), (nan, 1.0), (inf, -inf), (1j, 2j), (None, 1), (None, None),
        (S([1.123456789, 2]), S([1.123456788, 2])), (S([1e10, 1]), S([1.00001e10, 1])), (S([4395065348745.5643764887869876]), S([0])), (S([100, 200], "u1"), S([200, 100], "u1")), (S([1, 2, 3], "u2"), S([3, 2, 1], "u2")),
        (S([2**70, 1], object), S([2**70, 2], object)), (S([1, 2], object), S([1, 2])), (S([1.5, nan], object), S([1.5, nan])), (S(1, object), S(2, object)), (S(["a", None], object), S(["a", 1], object)), (S([0, 0], object), S([1, 0], object)), (S([[1], 2], object), S([[1], 3], object)), (S([1, 2], object), 1), (2**70, 2**71), (S([1, 2], object), S(["a", "b"])), (S([1.5, 3], object), S([2, 3], object)),
        (S(["2000-01-01", "NaT"], "M8[D]"), S(["2000-01-02", "NaT"], "M8[D]")), (S(["2000-01-01", "NaT"], "M8[D]"), S(["NaT", "2000-01-02"], "M8[D]")), (S(["2000-01-01"], "M8[D]"), S(["2000-01-01"], "M8[s]")), (S([1, 2], "m8[s]"), S([1, 4], "m8[s]")), (S([1, "NaT"], "m8[s]"), S([1, "NaT"], "m8[s]")), (S([0, 2], "m8[s]"), S([0, 0], "m8[s]")), (S([60, 2], "m8[s]"), S([1, 2], "m8[m]")), (S(["NaT"], "M8[s]"), S(["NaT"], "m8[s]")), (S([1, 2], "m8[s]"), S([1, 3])), (S(["2000-01-01"], "M8[D]"), S([1])), (S(1, "m8[D]"), S(2, "m8[D]")), (S(["NaT", "NaT"], "M8[D]"), np.datetime64("NaT")), (S(["NaT", 1], "m8[D]"), np.timedelta64(3, "D")),
    ]  # fmt: skip
    T = [StringDType(), StringDType(na_object=nan), StringDType(na_object=None), StringDType(na_object="x"), StringDType(coerce=False)]
    plain, with_nan, with_none, with_x, strict = T
    pairs += [
        (S(["a", "b"], plain), S(["a", "c"], plain)), (S(["a", "b"], plain), S(["a", "b"])), (S(["a", "b"], plain), S(["a", "c"])), (S(["a", nan], with_nan), S(["a", nan], with_nan)), (S(["a", nan], with_nan), S(["b", nan], with_nan)), (S(["a", nan], with_nan), S([nan, "a"], with_nan)),
        (S(["a", None], with_none), S(["a", None], with_none)), (S(["a", None], with_none), S(["a", "b"], with_none)), (S(["a", "x"], with_x), S(["a", "y"], with_x)), (S(["a", "b"], plain), "a"), (S("a", plain), S("b", plain)), (S(["a", nan], with_nan), S(["a", "b"], plain)), (S(["a"], strict), S(["b"], strict)), (S([nan, nan], with_nan), S(nan, with_nan)),
    ]  # fmt: skip
    for i, (x, y) in enumerate(pairs):
        check(ALL, x, y)
        for name in ("assert_array_equal", "assert_array_less", "assert_allclose", "assert_equal"):
            check([name], x, y, err_msg="message", strict=True)
            check([name], y, x, err_msg="one\ntwo", verbose=False)
        check(["assert_allclose"], x, y, rtol=0.5, equal_nan=False)
        check(["assert_allclose"], x, y, rtol=1e-3, atol=1)
        check(["assert_array_almost_equal"], x, y, decimal=0, err_msg="message")
        check(["assert_array_almost_equal"], y, x, decimal=-1, verbose=False)
        check(["assert_array_almost_equal"], y, x, 14)
        compare("greater_equal", x, y, header="Header", precision=3, err_msg="m", names=("LEFT", "RIGHT"))
        compare("equal", x, y, equal_nan=False, equal_inf=False)
        if i < 12:
            for name in ("all", "value", "empty", "linalg", "type", "index"):
                compare(name, x, y)
                compare(name, x, y, header="Header\nmore", err_msg="message", verbose=i % 2 == 0)
    check(["assert_array_almost_equal"], S([1.0]), S([2.0]), 400)
    check(["assert_array_almost_equal"], S([1.0]), S([2.0]), -400)
    for rtol, atol in [(np.float32(0.1), 0), (0, 1e-20), (1e-7, S([1.0, 0.0])), (S([0.1, 0.2]), 0), (S(0.25), S(1)), (1, 10**6), (nan, 0), (0, inf), (True, False), (1j, 0), (0, np.uint8(3)), (0, np.timedelta64(1, "ns")), (0.5, np.timedelta64(2, "s"))]:  # fmt: skip
        check(["assert_allclose"], S([1.0, 2.0]), S([1.0, 2.5]), rtol=rtol, atol=atol)
        check(["assert_allclose"], S([1, 2], "m8[s]"), S([1, 9], "m8[s]"), rtol=rtol, atol=atol)


def ulps():
    rng = files["_random"].rng
    names = ["assert_array_max_ulp", "nulp_diff"]
    S = np.array
    for x, y in [
        (S([1.0]), S([1.0 + 4 * 2.0**-52])), (1.0, 1.0), (0.0, -0.0), (S([0.0]), S([5e-324])), (S([-5e-324]), S([5e-324])), (nan, nan), (S([nan]), S([1.0])), (S([inf]), S([-inf])), (S([inf]), S([1.7976931348623157e308])), (S([1, 2]), S([1, 3])), (S([1, 2]), S([1.0, 2.0], "f4")),
        (S([1.0, 2.0], "f2"), S([1.0, 3.0], "f2")), (S([[1.0, 2.0]]), S([1.0])), (S([1.0, 2.0]), S(1.0)), (S([1j]), S([1j])), (S([1j]), S([2.0])), (S([]), S([])), (S(["a"]), S(["b"])), (S([True]), S([False])), (S([1.0], ">f4"), S([1.5], ">f4")), (S([1.0], ">f8"), S([1.0])), (S([1], "u8"), S([2], "i1")),
        (S([1], object), S([2], object)), (S([1], "m8[s]"), S([2], "m8[s]")),
    ]:  # fmt: skip
        check(names, x, y)
        check(["assert_array_max_ulp"], x, y, maxulp=2.5)
        check(names, x, y, dtype=np.dtype("f4"))
        x, y = np.asarray(x), np.asarray(y)
        check(["nulp_diff"], x, y, dtype=np.dtype("i4"))
        for nulp in (1, 0, 5.5, np.int8(3), 10**6):
            check(["assert_array_almost_equal_nulp"], x, y, nulp)
    for _ in range(120):
        dt = np.dtype(str(rng.choice(["f2", "f4", "f8", "F", "D"])))
        real = {"F": "f4", "D": "f8"}.get(dt.char, dt)
        x = rng.normal(size=5).astype(real) * np.array(10.0, real) ** rng.integers(-3, 3)
        steps = rng.integers(0, 6, 5)
        y = x.copy()
        for i, n in enumerate(steps):
            for _ in range(n):
                y[i] = np.nextafter(y[i], np.array(inf if rng.random() < 0.7 else -inf, real))
        if dt.kind == "c":
            x, y = x + 1j * np.roll(x, 1), y + 1j * np.roll(x, 1)
        n = int(rng.integers(0, 8))
        for name in names:
            record(name, getattr(utils, name), x, y, topic="_random")
        record("assert_array_max_ulp", utils.assert_array_max_ulp, x, y, maxulp=n, topic="_random")
        record("assert_array_almost_equal_nulp", utils.assert_array_almost_equal_nulp, x, y, n, topic="_random")


def random_arrays():
    rng = files["_random"].rng
    codes = list("?bBhHiIlLqQefdFD")
    shapes = [(), (), (1,), (3,), (7,), (2, 3), (3, 1, 2), (0,), (2, 0)]
    for _ in range(1300):
        shape = shapes[rng.integers(len(shapes))]
        dx = np.dtype(str(rng.choice(codes)))
        dy = dx if rng.random() < 0.5 else np.dtype(str(rng.choice(codes)))
        big = 10.0 ** rng.integers(0, 3)
        x = rng.normal(size=shape) * big
        y = x + rng.normal(size=shape) * big * 10.0 ** rng.integers(-9, 1) * (rng.random(shape) < 0.5)
        x, y = np.asarray(x), np.asarray(y)
        if dx.kind == "u" or dy.kind == "u":
            x, y = abs(x), abs(y)
        with np.errstate(all="ignore"):
            x, y = np.asarray(x.astype(dx)), np.asarray(y.astype(dy))
        for p, special in ((0.15, nan), (0.1, inf), (0.1, -inf)):
            where = rng.random(shape) < p * (rng.random() < 0.4)
            for a in (x, y):
                if a.dtype.kind in "fc" and rng.random() < 0.9:
                    a[where] = special
        if rng.random() < 0.2:
            y = np.asarray(y.ravel()[0] if y.size else y)
        if rng.random() < 0.05:
            x = x.astype(x.dtype.newbyteorder())
        if rng.random() < 0.5:
            x, y = y, x
        name = ["assert_array_equal", "assert_array_less", "assert_allclose", "assert_array_almost_equal", "assert_equal", "assert_almost_equal"][rng.integers(6)]
        kwargs = {}
        if name == "assert_allclose":
            kwargs = {"rtol": 10.0 ** int(rng.integers(-9, 1)), "atol": float(rng.choice([0, 1e-3, 1])), "equal_nan": bool(rng.random() < 0.8)}
        elif "almost" in name:
            kwargs = {"decimal": int(rng.integers(-1, 10))}
        elif rng.random() < 0.2:
            kwargs = {"strict": True}
        record(name, getattr(utils, name), x, y, topic="_random", **kwargs)


numpy_tests()
messages()
objects()
arrays()
ulps()
strings()
pretty()
random_arrays()
print("not recorded:", dict(skipped))
for g in files.values():
    g.save()
