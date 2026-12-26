"""Random dtypes, alone and in pairs: the same questions to NumPy and to this port."""

import random

import pytest
from conftest import same

CODES = "? b B h H i I l L q Q e f d F D".split()
UNITS = "Y M W D h m s ms us ns ps fs as".split()


def simple(r, times):
    k = r.random() * (1 if times else 0.8)
    if k < 0.45:
        return r.choice(["", "", ">", "<"]) + r.choice(CODES)
    if k < 0.8:
        return r.choice(["", ">"]) + r.choice("SUV") + str(r.choice([1, 2, 3, 4, 5, 8, 11, 20, 21, 24, 25, 32, 48]))
    if k < 0.95:
        return r.choice(["", ">"]) + r.choice("Mm") + "8[" + r.choice(["", "3", "25"]) + r.choice(UNITS) + "]"
    return r.choice("SUV")


def spec(r, depth=0, times=True):
    """What `np.dtype` takes."""
    k = r.random()
    if k < 0.6 or depth > 2:
        return simple(r, times)
    if k < 0.8:
        fields = []
        for i in range(r.randint(0, 3)):
            name = "abc"[i] if r.random() < 0.9 else r.choice("abcx")
            field = ((f"t{i}", name) if r.random() < 0.15 else name, spec(r, depth + 1, times))
            fields.append(field + r.choice([(), (), (), ((2,),), ((1, 2),)]))
        return fields
    if k < 0.9:
        return spec(r, depth + 1, times), r.choice([(2,), (1,), (2, 2), 3])
    if k < 0.95:
        return ",".join(simple(r, times) for _ in range(r.randint(1, 3))) + ","
    given = {"names": ["a", "b"], "formats": [spec(r, depth + 1, times), spec(r, depth + 1, times)]}
    given["offsets"] = r.choice([[0, 128], [256, 1], [8, 8]])
    if r.random() < 0.3:
        given["itemsize"] = r.choice([4096, 4, 4100])
    return given


def alone(specs):
    def plain(x):
        if isinstance(x, np.dtype):
            return type(x).__name__, repr(x), x.str, x.itemsize, x.alignment, x.flags, x.isalignedstruct
        if isinstance(x, dict):
            x = list(x.items())
        return [plain(y) for y in x] if isinstance(x, (list, tuple)) else x

    def maybe_error(make):
        try:
            return plain(make())
        except Exception as e:
            return type(e).__name__, str(e)

    def ask(given, align):
        d = np.dtype(given, align=align)
        facts = [d, d.str, d.name, repr(d), str(d), d.itemsize, d.alignment, d.flags, d.isnative, d.isalignedstruct, d.hasobject]
        facts.append(maybe_error(lambda: d.descr))
        facts += [d.newbyteorder(order) for order in ("S", "<", "=", ">")]
        facts.append(d.__reduce__()[2])
        if d.names is not None:
            facts += [d.names, sorted(d.fields.items()), maybe_error(lambda: d[["b", "a"]]), maybe_error(lambda: d[-1])]
        return facts, d.subdtype
    return [maybe_error(lambda: ask(given, align)) for given in specs for align in (False, True)]


def pairs(specs):
    def plain(x):
        if isinstance(x, np.dtype):
            return type(x).__name__, repr(x), x.str, x.itemsize, x.alignment, x.flags, x.isalignedstruct
        if isinstance(x, dict):
            x = list(x.items())
        return [plain(y) for y in x] if isinstance(x, (list, tuple)) else x

    def maybe_error(make):
        try:
            return plain(make())
        except Exception as e:
            return type(e).__name__, str(e)

    def ask(a, b):
        a, b = np.dtype(a), np.dtype(b)
        kinds = [np.can_cast(a, b, rule) for rule in rules]
        order = a == b, a != b, a < b, a <= b, a > b, a >= b, hash(a) == hash(b)
        promoted = maybe_error(lambda: np.promote_types(a, b))
        method = np.umath._get_castingimpl(type(a), type(b))
        return kinds, order, promoted, repr(method), maybe_error(lambda: method._resolve_descriptors((a, b)))
    rules = ["no", "equiv", "safe", "same_kind", "unsafe"]
    return [maybe_error(lambda: ask(a, b)) for a, b in specs]


def check(ask, specs):
    kind, found = same(ask, specs)[:2]
    assert kind == "value"
    found = str(found)
    # Most of the questions must have an answer.
    assert found.count("NameError") == 0, found[max(0, found.find("NameError") - 300):][:600]
    assert found.count("Error") < len(found) / 200


@pytest.mark.parametrize("seed", range(4))
def test_alone(seed):
    r = random.Random(seed)
    check(alone, [spec(r) for _ in range(150)])


@pytest.mark.parametrize("seed, times", [*((seed, False) for seed in range(4)), pytest.param(4, True, marks=pytest.mark.xfail(reason="late: needs W-datetime"))])
def test_pairs(seed, times):
    r = random.Random(100 + seed)
    specs = [spec(r, times=times) for _ in range(40)]
    check(pairs, [(r.choice(specs), r.choice(specs)) for _ in range(300)])


def strided(cases):
    """Casts through `_simple_strided_call`, between arrays at any address and distance."""
    found = []
    for a, b, n, raw, layouts in cases:
        a, b = np.dtype(a), np.dtype(b)
        arrays, memory = [], []
        for d, (offset, gap, backwards), data in zip((a, b), layouts, (raw, None)):
            step = d.itemsize + gap
            memory.append(np.zeros(n * step + 16, "i1"))
            if data:
                memory[-1][:] = (data * len(memory[-1]))[:len(memory[-1])]
            x = np.ndarray((n,), d, memory[-1], offset, (step,))
            arrays.append(x[::-1] if backwards else x)
        try:
            np.umath._get_castingimpl(type(a), type(b))._simple_strided_call(tuple(arrays))
            found.append(memory[1].tolist())
        except Exception as e:
            found.append((type(e).__name__, str(e)))
    return found


@pytest.mark.parametrize("seed", range(3))
def test_strided(seed):
    r = random.Random(200 + seed)
    kinds = ["?", "b", "B", ">h", "i", ">i", ">Q", "e", ">e", "f", ">d", ">D", "S1", "S9", "U1", "U3", ">U3", "V3", "V8", "i4,i4", "(2,)i2", [], [("b", "f8")], [("a", "f4"), ("b", ("i2", (2,)))],
             [("x", ">i2"), ("y", "U1")], (("i2", (2,)), (2,)), {"names": ["a", "b"], "formats": ["i2", "S3"], "offsets": [4, 0]}]
    cases = []
    for _ in range(300):
        a = r.choice(kinds)
        b = a if r.random() < 0.2 else r.choice(kinds)
        # Digits and zeros, so that many texts are numbers.
        raw = [r.choice([0, 0, 0, 1, 48, 49, 50, 65]) for _ in range(40)]
        layouts = [(r.choice([0, 0, 1, 3]), r.choice([0, 0, 1, 3, 8]), r.random() < 0.2) for _ in "ab"]
        cases.append((a, b, r.randint(0, 5), raw, layouts))
    kind, found = same(strided, cases)[:2]
    assert kind == "value" and str(found).count("Error") < 200


def fail_attribute(names, values, missing):
    """Attributes that fail with an error count as missing."""
    def bad(self):
        raise KeyError(5)
    found = []
    for broken in names:
        attributes = {name: property(lambda self, value=value: value) for name, value in zip(names, values)}
        x = type("X", (), attributes | {broken: property(bad)})()
        a = np.zeros(1, missing)
        try:
            a[0] = x
            found.append(a.tolist())
        except Exception as e:
            found.append((type(e).__name__, str(e)))
    return found


@pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")
def test_failing_attributes():
    same(fail_attribute, ["year", "month", "day", "hour", "minute", "second", "microsecond", "tzinfo"], [2000, 2, 29, 1, 2, 3, 4, None], "M8[us]")
    same(fail_attribute, ["days", "seconds", "microseconds"], [3, 4, 5], "m8[us]")


def test_repeated_names():
    """Names are searched in another way if there are many of them."""

    def ask():
        found = []
        for count in (2, 11, 12, 13, 14, 30):
            for old in {0, count // 2, count - 1}:
                for title in (False, True):
                    fields = [((f"t{i}", f"n{i}"), "i1") for i in range(count)]
                    again = f"t{old}" if title else f"n{old}"
                    for new in ((again, "i1"), ((again, "x"), "i1"), (("x", again), "i1"), ("x", "i1")):
                        names = [f"n{i}" for i in range(count)] + [new[0] if type(new[0]) is str else new[0][1]]
                        titles = [f"t{i}" for i in range(count)] + [None if type(new[0]) is str else new[0][0]]
                        formats = ["i1"] * (count + 1)
                        for spec in (fields + [new], dict(names=names, formats=formats, titles=titles)):
                            try:
                                found.append(np.dtype(spec).itemsize)
                            except Exception as e:
                                found.append((type(e).__name__, str(e)))
        return found

    kind, found = same(ask)[:2]
    assert kind == "value"
    assert "more than once" in str(found) and "31" in str(found)
