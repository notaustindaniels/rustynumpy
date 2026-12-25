"""Tests of golden.py itself: `python tools/golden/test_golden.py`, or with pytest.

What it encodes is tested by replaying it: crates/testkit/tests/selftest.rs.
"""

import json
import tempfile
import pathlib

import golden
from golden import *  # noqa: F403  (must come before numpy)
import numpy as np


def raises(kind, text, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except kind as e:
        assert text in str(e), f"{text!r} is not in {str(e)!r}"
    else:
        raise AssertionError(f"no {kind.__name__}")


def recorder(**kwargs):
    return Golden("testkit", "unused", **kwargs)


def last(g):
    return json.loads(g.lines[-1])


def test_identical_cases_are_noticed():
    g = recorder()
    g.case("add", np.add, np.arange(3), 1)
    raises(ValueError, "identical to case 0", g.case, "add", np.add, np.arange(3), 1)
    # Another dtype, layout, type of scalar, name or keyword makes a difference.
    g.case("add", np.add, np.arange(3), 1.0)
    g.case("add", np.add, np.arange(3), True)
    g.case("add", np.add, np.arange(3.0), 1)
    g.case("add", np.add, np.arange(6)[:3], 1)
    g.case("add2", np.add, np.arange(3), 1)
    g.case("add", np.add, np.arange(3), 1, dtype="f8")
    # So does shared memory.
    a = np.arange(3)
    g.case("add", np.add, a, a)
    g.case("add", np.add, a, a.copy())
    assert len(g.lines) == 9

    g = recorder(duplicates="skip")
    assert g.case("neg", np.negative, 1) == -1
    assert g.case("neg", np.negative, 1) is None
    assert len(g.lines) == 1 and g.stats["neg"]["duplicates"] == 1


def test_arguments_are_recorded_as_before_the_call():
    g = recorder()
    a = np.arange(3)

    def increment(x):
        x += 1

    raises(ValueError, "modified argument 0, which is not listed", g.case, "inc", increment, a)
    assert not g.lines
    a = np.arange(3)
    g.case("inc", increment, a, mutates=0)
    record = last(g)
    assert record["bufs"][0]["x"] != record["after"]["0"]["x"]
    g.case("inc", lambda x: increment(x), a, mutates=0)
    assert last(g)["bufs"][0]["x"] == record["after"]["0"]["x"]

    # Also through views, in tuples and in object arrays.
    def second(pair):
        pair[1][0] = 9

    raises(ValueError, "modified argument", g.case, "f", second, (a, np.arange(4)))
    g.case("f", second, (a, np.arange(4)), mutates=(0,))
    o = np.array([1, None], object)
    raises(ValueError, "modified argument 0", g.case, "g", lambda x: x.fill(3), o)

    raises(ValueError, "not an argument", g.case, "g", np.negative, a, mutates=1)
    raises(ValueError, "not an argument", g.case, "g", np.negative, a, mutates="out")
    raises(TypeError, "changed the shape", g.case, "g", lambda x: x.setflags(write=0), np.arange(3))


def test_memory_blocks():
    g = recorder()
    root = np.arange(10)
    g.case("f", lambda *a: None, root[2:4], root[::-3], np.arange(2), np.broadcast_to(root[:1], 3))
    record = last(g)
    assert [a["a"]["buf"] for a in record["args"]] == [0, 0, 1, 0]
    assert [a["a"].get("off", 0) for a in record["args"]] == [16, 72, 0, 0]
    assert record["args"][1]["a"]["st"] == [-24]
    assert record["args"][3]["a"]["ro"] and "ro" not in record["args"][0]["a"]
    # Unaligned memory, and memory that belongs to something else than an array.
    data = bytearray(17)
    g.case("f", lambda *a: None, np.frombuffer(data, "i2", 8, 1), np.frombuffer(data, "u1"))
    record = last(g)
    assert len(record["bufs"]) == 1 and record["args"][0]["a"]["off"] == 1
    # Empty views of a block, also in the presence of others.
    g.case("f", lambda *a: None, root[5:5], root[::-1][10:], root[:1], np.empty((0, 2)))
    assert [a["a"]["buf"] for a in last(g)["args"]] == [0, 0, 0, 1]
    raises(TypeError, "bytes of memory", g.case, "f", np.sum, np.zeros(10**7)[:2])


def test_what_cannot_be_recorded_is_refused():
    g = recorder()
    for value, text in [
        (np.matrix([[1]]), "matrix"),
        (np.ma.array([1]), "MaskedArray"),
        (np.rec.array([(1,)], dtype=[("a", "i4")]), "recarray"),
        (iter([1]), "list_iterator"),
        (range(3), "range"),
        ({1}, "set"),
        (len, "builtin_function"),
        (np.dtype("i4", metadata={"a": 1}), "metadata"),
        (np.array(1) / np.longdouble(3), "longdouble"),
        (np.zeros(2, [("a", "g")]), "longdouble"),
    ]:
        raises(golden.Unencodable, text, g.case, "f", lambda x: None, value)
        raises(golden.Unencodable, text, g.case, "f", lambda value=value: value)
    raises(golden.Unencodable, "address", g.case, "f", lambda: np.array([object()]))
    raises(golden.Unencodable, "too large", g.case, "f", np.zeros, 10**6)
    # Mistakes in a generator are not recorded as errors of NumPy.
    raises(NameError, "undefined", g.case, "f", lambda: undefined)  # noqa: F821
    assert not g.lines
    raises(ValueError, "no cases", g.save)


def test_outcomes():
    g = recorder()
    assert g.case("f", np.reshape, np.arange(3), (2, 2)) is None
    message = "cannot reshape array of size 3 into shape (2,2)"
    assert last(g)["err"] == ["ValueError", message] and "ok" not in last(g)
    assert g.stats["f"]["ValueError"] == 1
    g.case("f", np.divide, 1.0, 0.0)
    warning = ["RuntimeWarning", "divide by zero encountered in divide"]
    assert last(g)["warn"] == [warning]
    # The same warning is recorded every time.
    g.case("f", np.divide, 2.0, 0.0)
    assert last(g)["warn"] == [warning]
    # Uninitialised padding does not reach the file.
    dt = np.dtype([("a", "i1"), ("b", "i4")], align=True)
    a = np.full(8, 255, "u1").view(dt)
    g.case("f", np.copy, a)
    assert golden.base64.b64decode(last(g)["ok"]["a"]["x"]) == b"\xff\0\0\0" + b"\xff" * 4


def test_layouts():
    a = np.arange(24).reshape(2, 3, 4)
    names = ["C", "F", "strided", "reversed", "transposed", "unaligned", "byteswapped"]
    for name in names:
        (x,) = layouts(a, only=[name])
        assert np.array_equal(x, a), name
    (x,) = layouts(a, only=["broadcast"])
    assert x.strides[0] == 0 and np.array_equal(x[1], a[0])
    assert len(list(layouts(a))) == 9 and len(list(layouts(a, skip=["C", "readonly"]))) == 7
    raises(ValueError, "unknown layouts", lambda: list(layouts(a, only=["c"])))
    flags = [x.flags for x in layouts(a)]
    assert sum(not f.aligned for f in flags) == 1 and sum(not f.writeable for f in flags) == 1
    # Memory of its own each time, and no layout twice.
    assert not any(np.shares_memory(a, x) for x in layouts(a))
    for shape in [(), (0,), (1,), (1, 1), (2, 0, 3)]:
        found = [(x.strides, x.dtype.str, x.flags.num) for x in layouts(np.zeros(shape))]
        assert len(found) == len(set(found)) and len(found) >= 3


def test_inputs_cover_every_dtype():
    kinds = {d.kind for d in ALL_DTYPES}
    assert kinds == set("biufcmMSUVOT")
    for d in ALL_DTYPES + LONGDOUBLES[:1]:
        s = special(d)
        assert s.dtype == d and s.ndim == 1 and len(s) > 1
        for shape in [3, (), (2, 0), (2, 3)]:
            x = sample(d, shape, np.random.default_rng(1))
            assert x.dtype == d and x.dtype.char == d.char
            assert x.shape == ((shape,) if shape == 3 else shape)
    for d in FLOATS + COMPLEX:
        assert np.isnan(special(d)).any() and np.isinf(special(d)).any()
        assert np.isfinite(sample(d, 1000, np.random.default_rng(1))).all()
    x = sample("i8", 1000, np.random.default_rng(1))
    assert (abs(x) < 100).any() and (abs(x) > 2**60).any()


def test_files():
    old = golden.ROOT, golden.sys.argv
    with tempfile.TemporaryDirectory() as d:
        golden.ROOT = pathlib.Path(d)
        try:

            def write(n):
                g = recorder()
                for x in sample("f8", n, g.rng):
                    g.case("f", np.sin, float(x))
                g.save()

            write(3)
            first = golden.path("testkit", "unused").read_bytes()
            write(3)
            assert golden.path("testkit", "unused").read_bytes() == first
            golden.sys.argv = ["gen.py", "--check"]
            write(3)
            raises(SystemExit, "differs from what this generator produces", write, 4)
            assert golden.path("testkit", "unused").read_bytes() == first
            raises(
                SystemExit,
                "differs from what this generator produces: record 0",
                golden.write_records,
                "testkit",
                "unused",
                [{"a": 1}] * 3,
            )
            golden.sys.argv = ["gen.py"]
            noise = np.random.default_rng(0).bytes(2 * 10**6)
            raises(SystemExit, "over the limit", write_records, "testkit", "x", [raw_bytes(noise)])
        finally:
            golden.ROOT, golden.sys.argv = old


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"{name}: ok")
