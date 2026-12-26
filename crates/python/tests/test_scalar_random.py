"""Random operations of scalars, among them subclasses, objects with operators of their own and
elements with fields."""

import pytest

from conftest import same_items


def operators(seed):
    from shown import observe
    import operator, random, struct

    rng = random.Random(seed)
    names = "bool int8 uint8 int16 int32 uint32 int64 uint64 longlong float16 float32 float64 complex64 complex128"
    plain = [getattr(np, name) for name in names.split()]

    def derived(t):
        bodies = [
            {},
            {"__array_ufunc__": None},
            {"__array_priority__": 50.0},
            {"__radd__": lambda a, b: "radd", "__rmul__": lambda a, b: NotImplemented,
             "__rsub__": lambda a, b: ("rsub", type(b).__name__), "__lt__": lambda a, b: "lt"},
        ]
        return type("Own", (t,), rng.choice(bodies))

    class Array:
        def __array__(self, dtype=None, copy=None): return np.array(3.0, dtype=dtype)
    class Refuses:
        __array_ufunc__ = None
        def __radd__(self, other): return "refuses"
        def __rpow__(self, other, modulo=None): return "refuses **"
        def __lt__(self, other): return "refuses <"
    class Priority:
        __array_priority__ = 1000
        def __radd__(self, other): return "priority"
    class Number(int):
        def __radd__(self, other): return "number"
    class Real(float): pass

    def part(size):
        if rng.random() < 0.5:
            return rng.choice([0.0, -0.0, 1.0, -2.5, 3.0, 1 / 3, float("inf"), -float("inf"), float("nan")])
        return struct.unpack({2: "e", 4: "f", 8: "d"}[size], rng.randbytes(size))[0]

    def scalar():
        t = rng.choice(plain)
        d = np.dtype(t)
        if d.kind in "iu":
            low, high = int(np.iinfo(d).min), int(np.iinfo(d).max)
            value = rng.choice([low, high, high - 1, max(low, -1), 0, 1, 3, 7, rng.randint(low, high)])
        elif d.kind == "f":
            value = part(d.itemsize)
        else:
            value = complex(part(d.itemsize // 2), part(d.itemsize // 2)) if d.kind == "c" else rng.random() < 0.5
        return (t if d.kind == "b" or rng.random() < 0.6 else derived(t))(value)

    def other():
        return rng.choice([
            rng.randint(-300, 300), 2**63, -(2**63) - 1, 2**64, 1.5, -0.0, 1e300, float("nan"), 2 + 1j, True, None, [1, 2], (),
            Array(), Refuses(), Priority(), Number(4), Real(2.5), np.array(3, "i2"), np.array([1, 2], "i1"), {}, int])

    def call(f, a, b):
        result = f(a, b)
        for x in result if type(result) is tuple else (result,):
            if isinstance(x, np.ndarray) and x.dtype.kind in "fc":
                # The sign of NaN depends on how the compiler orders operands.
                for part in (x.real, x.imag) if x.dtype.kind == "c" else (x,):
                    part[part != part] = float("nan")
        return result

    binary = "add sub mul truediv floordiv mod lshift rshift and_ or_ xor lt le eq ne gt ge".split()
    functions = [getattr(operator, name) for name in binary] + [divmod]
    methods = "__radd__ __rsub__ __rmul__ __rtruediv__ __rdivmod__ __rand__ __add__ __lt__ __eq__".split()
    found = []
    for i in range(6000):
        a, b = scalar(), scalar() if rng.random() < 0.6 else other()
        errors = {kind: rng.choice(["ignore", "warn", "raise"]) for kind in ("over", "divide", "invalid", "under")}
        name = rng.choice(methods)
        f = rng.choice(functions) if rng.random() < 0.8 else lambda a, b: getattr(a, name)(b)
        if rng.random() < 0.3 and getattr(f, "__name__", "") != "<lambda>":
            a, b = b, a
        with np.errstate(**errors):
            found.append(((i, getattr(f, "__name__", ""), type(a).__name__, type(b).__name__), observe(call, f, a, b)))
    return found


@pytest.mark.parametrize("seed", [1, 2])
def test_operators(seed):
    same_items(operators, seed)


def elements(seed):
    from shown import observe
    import copy, pickle, random

    rng = random.Random(seed)
    formats = ["i1", "<i4", ">i4", "f8", ">f2", "c8", "S3", "U2", "?", "V3", "(2,)i2", "(1,)S2"]

    def structure(depth=0):
        fields = []
        for i in range(rng.randint(1, 3)):
            name = f"{rng.choice('abc')}{i}"
            inner = structure(1) if depth == 0 and rng.random() < 0.3 else np.dtype(rng.choice(formats))
            fields.append(((f"T{i}", name) if rng.random() < 0.2 else name, inner))
        return np.dtype(fields)

    def index(d):
        return rng.choice([
            *d.names, *d.fields, 0, 1, -1, 5, -4, (), ..., None, "z", b"a0", 1.0, np.int8(0), 2**64, slice(1), (0,), np.str_(d.names[0])])

    found = []
    for i in range(1500):
        d = structure()
        if rng.random() < 0.3:
            d = np.dtype((np.record, d))
        a = np.zeros(3, d)
        if "U" not in repr(d):  # code points, which not all numbers are
            limit = 1 if "?" in repr(d) else 255
            a.view("u1")[...] = np.array([rng.randint(0, limit) for _ in range(3 * d.itemsize)], "u1")
        a.flags.writeable = rng.random() < 0.7
        x, key, value = a[1], index(d), rng.choice([0, 1.5, b"zz", None, np.float32(2), [1], (1, 2)])
        kind, offset = rng.choice(["i1", "<i2", "S2", "f8"]), rng.randint(-1, 6)

        def assign():
            x[key] = value
            return x, a

        def set_field():
            return x.setfield(1, kind, offset), x, a

        actions = {
            "get": lambda: x[key],
            "set": assign,
            "getfield": lambda: x.getfield(kind, offset),
            "setfield": set_field,
            "facts": lambda: (x.flags, x.base is a, x.dtype is a.dtype, x.nbytes, x.itemsize, x.shape, len(x)),
            "text": lambda: (repr(x), str(x), f"{x}"),
            "items": lambda: (x.item(), list(x)),
            "copies": lambda: (copy.copy(x), copy.deepcopy(x), x.copy(), pickle.loads(pickle.dumps(x))),
            "buffer": lambda: (memoryview(x), bytes(x)),
            "view": lambda: (x.view(d), x.view(d).dtype.type, x.view((np.record, d)), x.view((np.record, d)).dtype.type),
            "hash": lambda: hash(x) == hash(a[1]),
        }
        name = rng.choice(list(actions))
        found.append(((i, name, repr(d), repr(key), type(value).__name__), observe(actions[name])))
    return found


def test_elements():
    same_items(elements, 1)
