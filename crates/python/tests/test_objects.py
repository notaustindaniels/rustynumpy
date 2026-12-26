"""Elements that are Python objects: operators, functions, and storing objects as numbers."""

import decimal
import fractions
import itertools
import operator
import resource
import subprocess
import sys

import pytest
from conftest import ROOT, compiled, errstate, real, real_outcome, selftest
from outcome import outcome

VALUES = [0, 1, -7, 3, 2**70, True, 2.5, -0.0, float("inf"), 1 + 2j, "ab", b"ab", [1, 2], (1,), None, {1, 2}, {"a": 1},
          fractions.Fraction(7, 3), decimal.Decimal("1.5")]
BINARY = "add sub mul truediv floordiv mod divmod pow lshift rshift and_ or_ xor matmul".split()


def same(a, b):
    return type(a) is type(b) and repr(a) == repr(b)


@pytest.mark.parametrize("name", BINARY)
def test_binary(name):
    s = selftest()
    function = divmod if name == "divmod" else getattr(operator, name)
    for a, b in itertools.product(VALUES, repeat=2):
        if name in ("pow", "lshift") and 2**70 in (a, b):
            continue
        want, got = outcome(function, a, b), outcome(s.binary, name, a, b)
        if name == "pow" and want[0] == "raises" and want[1] == "TypeError":
            # The operator and the function `pow` have different messages; ours is the C function.
            want = outcome(pow, a, b)
        assert same(got, want), (name, a, b)


@pytest.mark.parametrize("name", "lt le eq ne gt ge".split())
def test_compare(name):
    for a, b in itertools.product(VALUES + [float("nan")], repeat=2):
        want = outcome(getattr(operator, name), a, b)
        assert same(outcome(selftest().compare, name, a, b), want), (name, a, b)


def test_compare_returns_any_object():
    class Odd:
        def __lt__(self, other):
            return ["less", other]

    assert selftest().compare("lt", Odd(), 3) == ["less", 3]


@pytest.mark.parametrize("name", "neg pos abs invert".split())
def test_unary(name):
    for a in VALUES:
        if name == "invert" and a is True:
            continue  # a DeprecationWarning, below
        want = outcome(getattr(operator, name), a)
        got = outcome(selftest().unary, name, a)
        assert same(got, want), (name, a)


def test_warnings_inside_operators():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(DeprecationWarning):
            selftest().unary("invert", True)


def object_math(name, *args):
    """`np.gcd` and others for object arrays."""
    args = [eval(a, {"F": __import__("fractions").Fraction, "D": __import__("decimal").Decimal}) for a in args]
    arrays = []
    for a in args:
        array = np.empty(1, dtype=object)  # noqa: F821
        array[0] = a
        arrays.append(array)
    result = getattr(np, name)(*arrays)[0]  # noqa: F821
    return type(result).__name__, repr(result)


@pytest.mark.parametrize("name", ["floor", "ceil", "trunc"])
@pytest.mark.parametrize("value", ["2.5", "-2.5", "3", "True", "F(-7, 3)", "D('2.5')", "float('inf')", "float('nan')", "'a'",
                                   "None", "1j", "1e300"])
def test_rounding(name, value):
    want = real_outcome(object_math, name, value)
    result = outcome(selftest().math, name, eval(value, {"F": fractions.Fraction, "D": decimal.Decimal}))
    if result[0] == "value":
        result = ("value", (type(result[1]).__name__, repr(result[1])))
    assert result == want


@pytest.mark.parametrize("a, b", [
    ("12", "18"), ("-12", "18"), ("0", "0"), ("2**80", "2**75 * 3"), ("True", "2"), ("F(1, 2)", "F(3, 4)"),
    ("D('4.5')", "D('1.5')"), ("-4.5", "1.5"), ("4", "-1.5"), ("'a'", "3"), ("None", "1"), ("2.5", "2"),
])
def test_gcd(a, b):
    want = real_outcome(object_math, "gcd", a, b)
    scope = {"F": fractions.Fraction, "D": decimal.Decimal}
    result = outcome(selftest().math, "gcd", eval(a, scope), eval(b, scope))
    if result[0] == "value":
        result = ("value", (type(result[1]).__name__, repr(result[1])))
    assert result == want


def test_methods():
    s = selftest()

    class Number:
        value = 3

        def sqrt(self, *args):
            return ("root", args)

        def bad(self):
            raise ZeroDivisionError("here")

        @property
        def broken(self):
            raise KeyError("property")

    n = Number()
    assert s.call_method(n, "sqrt") == (("root", ()),)
    assert s.call_method(n, "sqrt", 1, 2) == (("root", (1, 2)),)
    assert s.call_method(n, "value") == "int", "not callable"
    with pytest.raises(ZeroDivisionError, match="here"):
        s.call_method(n, "bad")
    # Whatever happens while the method is looked up means that there is none: `np.sqrt` turns it
    # into the cause of a TypeError.
    error = s.call_method(n, "nothing")
    assert type(error) is AttributeError and str(error) == "'Number' object has no attribute 'nothing'"
    error = s.call_method(n, "broken")
    assert type(error) is KeyError and error.args == ("property",)


def object_argmax(values):
    if "np" not in globals():
        return selftest().object_argmax(values)
    import ctypes

    array = np.empty(len(values), object)  # noqa: F821
    for i, value in enumerate(values):
        if value is not ...:
            array[i] = value
        else:
            ctypes.c_void_p.from_address(array.ctypes.data + 8 * i).value = None
    return int(array.argmax())


@pytest.mark.parametrize("values", [[..., 1, 2], [None, 1, 2], [2, ..., 1], [2, None, 1], [..., ...], [1, 3, 3]])
def test_missing_objects(values):
    """Memory that never got an object is not the same as `None`."""
    assert outcome(object_argmax, values) == real_outcome(object_argmax, values)


def test_describe():
    class Text:
        def __repr__(self):
            return "R\u00e4\ud800"

        def __str__(self):
            return "S"

        def __bool__(self):
            return False

        def __hash__(self):
            return -5

    s = selftest()
    assert s.describe(Text()) == ("Text", False, -5, "R\u00e4\ufffd", "S")
    assert s.describe(None) == ("NoneType", False, hash(None), "None", "None")
    assert s.describe(decimal.Decimal(3)) == ("decimal.Decimal", True, hash(3), "Decimal('3')", "3")
    with pytest.raises(TypeError, match="unhashable type: 'list'"):
        s.describe([])


# ----------------------------------------------------------------------------------------
# numbers

CHARS = "?bBhHiIlLqQefdFD"


def store(char, value):
    """The bytes of `arr[()] = value`."""
    import warnings

    if isinstance(value, str) and value.startswith("="):
        value = eval(value[1:], {"F": __import__("fractions").Fraction, "D": __import__("decimal").Decimal})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if "np" in globals():
            array = np.empty((), np.dtype(char.lstrip(">")))  # noqa: F821
            if char[0] == ">":
                array = array.byteswap().view(array.dtype.newbyteorder())
            array[()] = value
            result = array.tobytes()
        else:
            result = selftest().store(char, value)
    return result, [(w.category.__name__, str(w.message)) for w in caught]


OBJECTS = [0, 1, -1, 127, 128, 255, 256, -129, 65536, 2**31, 2**32, 2**63 - 1, 2**63, 2**64 - 1, 2**64, -(2**63), 10**400, True,
           1.5, -1.5, 1e10, 1e39, 1e300, float("inf"), -float("inf"), float("nan"), -0.0, 65520.0, 3.4028235677973366e38,
           2 + 3j, 1e300 + 1j, None, "12", "1.5", "a", "1+2j", " 7 ", "", b"12", b"x", "=F(7, 2)", "=D('1.25')", "=[]", "=[1]",
           "=[1, 2]", "=(1,)", "=range(1)", "=object", "={}", "=bytearray(b'3')"]


@pytest.mark.parametrize("char", list(CHARS) + [">h", ">d", ">F", ">Q", ">e"])
def test_store(char):
    wrong = []
    for value in OBJECTS:
        want, got = real_outcome(store, char, value), outcome(store, char, value)
        if want != got and not (value != value and want[0] == got[0]):
            wrong.append((value, got, want))
    assert wrong == []


def item(char, data):
    result = np.frombuffer(data, np.dtype(char))[0].item()  # noqa: F821
    return type(result).__name__, repr(result)


@pytest.mark.parametrize("char", CHARS)
def test_load(char):
    s = selftest()
    size = real(f"np.dtype({char!r}).itemsize")
    patterns = [bytes(size), b"\1" + bytes(size - 1), b"\xff" * size, bytes(range(1, size + 1)), bytes([0x80] * size)]
    if char == "?":
        patterns = patterns[:2]
    for data in patterns:
        for order in ["", ">"] if size > 1 else [""]:
            value = s.load(order + char, data)
            assert (type(value).__name__, repr(value)) == real(item, order + char, data)




def test_store_calls_the_number_protocol():
    s = selftest()

    class Index:
        def __index__(self):
            return 300

    class Float:
        def __float__(self):
            return 2.5

    class Complex:
        def __complex__(self):
            return 1 + 2j

    class Raises:
        def __int__(self):
            raise KeyError("int")

        def __float__(self):
            raise KeyError("float")

        def __bool__(self):
            raise KeyError("bool")

    assert s.store("h", Index()) == (300).to_bytes(2, "little")
    assert s.load("d", s.store("d", Float())) == 2.5
    assert s.load("D", s.store("D", Complex())) == 1 + 2j
    assert s.load("D", s.store("D", Float())) == 2.5
    for char, message in [("i", "int"), ("d", "float"), ("?", "bool")]:
        with pytest.raises(KeyError, match=message):
            s.store(char, Raises())


def random_stores(seed, count):
    """Store random objects, many of them with their own idea of the number they are."""
    import decimal
    import fractions
    import random
    import struct
    import warnings

    class IntOfInt(int):
        def __int__(self):
            return 5

    class ReprOfInt(int):
        def __repr__(self):
            return "mine"

    class RaisingInt(int):
        def __int__(self):
            raise KeyError("no int")

    class FloatOfFloat(float):
        def __float__(self):
            return 8.25

    class Number:
        def __init__(self, value):
            self.value = value

    class Int(Number):
        def __int__(self):
            return self.value

    class Index(Number):
        def __index__(self):
            return self.value

    class Float(Number):
        def __float__(self):
            return self.value

    class Complex(Number):
        def __complex__(self):
            return self.value

    class Sequence(Float):
        def __len__(self):
            return 1

        def __getitem__(self, i):
            raise IndexError

    r = random.Random(seed)

    def integer():
        bits = r.choice([3, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 1100])
        return r.choice([-1, 1]) * ((1 << bits) + r.choice([-1, 0, 1, r.randrange(1 << bits)]))

    def real():
        return r.choice([struct.unpack("d", r.randbytes(8))[0], r.uniform(-70000, 70000), 65519.99, 65520.0, 2.0**-25,
                         3.4028235677973366e38, 1e300, -1e300, -1.0, 0.5, float("inf"), float("nan")])

    def value():
        kind = r.randrange(9)
        if kind < 3:
            return r.choice([int, IntOfInt, ReprOfInt, RaisingInt, Int, Index])(integer())
        if kind < 6:
            return r.choice([float, FloatOfFloat, Float, Sequence, decimal.Decimal])(real())
        if kind == 6:
            return r.choice([complex, Complex])(complex(real(), real()))
        if kind == 7:
            return r.choice([str(integer() % 2**70), str(real()), str(real()).encode(), fractions.Fraction(integer(), 7)])
        return r.choice([Float("x"), Int(1.5), Index("a"), Complex(1.0), [], [1], (), range(3), {}, bytearray(b"1"), "(1+2j)",
                         "1_0", "\u0663", "\ud800", "", b"\xff", ..., None])

    results = []
    for _ in range(count):
        char, object, mode = r.choice("bBhHiIlLqQefdFD"), value(), r.choice(["warn", "raise", "ignore"])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                if "np" in globals():
                    array = np.zeros((), char)  # noqa: F821
                    with np.errstate(over=mode):  # noqa: F821
                        array[()] = object
                    result = array.tobytes()
                else:
                    with errstate(over=mode):
                        result = selftest().store(char, object)
            except Exception as e:
                result = type(e).__name__, str(e), type(e.__cause__).__name__, str(e.__cause__)
        results.append((char, type(object).__name__, mode, result, [str(w.message) for w in caught]))
    return results


@pytest.mark.parametrize("seed", range(4))
def test_random_stores(seed):
    got, want = random_stores(seed, 1500), real(random_stores, seed, 1500)
    assert [pair for pair in zip(got, want) if pair[0] != pair[1]] == []


FAKES = """
import sys
sys.path.insert(0, {tests!r})
import conftest
class Config: pass
conftest.pytest_configure(Config())
s = conftest.selftest()
class Array:
    def __init__(self, ndim, scalar): self.ndim, self.scalar = ndim, scalar
    def __complex__(self): raise TypeError("only length-1 arrays")
    def __len__(self): raise TypeError("len() of unsized object")
    def __getitem__(self, i): raise TypeError
    def __int__(self): return 999999
    def __float__(self): raise TypeError("float of an array")
class Bool:
    def __index__(self): raise KeyError("never called")
class Namespace: pass
Namespace.Array, Namespace.Bool = Array, Bool
s.use_fakes(Namespace)
def raises(f, *args, **kwargs):
    try: f(*args, **kwargs)
    except Exception as e: return type(e).__name__, str(e)
{code}
"""


def with_fake_arrays(code):
    """Run code in a process where instances of `Array` and `Bool` pass for those of NumPy."""
    if "_not_ported" not in vars(compiled("numpy._core._multiarray_umath").ndarray):
        pytest.skip("there are real arrays")
    code = FAKES.format(tests=str(ROOT / "crates/python/tests"), code=code)
    done = subprocess.run([sys.executable, "-X", "dev", "-c", code], capture_output=True, text=True)
    assert (done.returncode, done.stderr) == (0, "")


def test_store_arrays():
    """`np.zeros((), "D")[()]` can get an array inside of an array of objects."""
    with_fake_arrays("""
assert s.load("D", s.store("D", Array(0, 1 + 2j))) == 1 + 2j
assert s.load("D", s.store("D", Array(0, Array(0, "3j")))) == 3j
assert raises(s.store, "D", Array(1, 0)) == ("TypeError", "only length-1 arrays")
itself = Array(0, None)
itself.scalar = itself
assert raises(s.store, "D", itself)[0] == "RecursionError"
# No check for overflow, and only arrays with dimensions are sequences.
assert s.store("b", Array(0, 0)) == (999999 % 256).to_bytes(1, "little")
assert raises(s.store, "d", Array(0, 0)) == ("TypeError", "float of an array")
assert raises(s.store, "d", Array(1, 0)) == ("ValueError", "setting an array element with a sequence.")
""")


def test_numpy_bool_is_no_index():
    with_fake_arrays("""
assert raises(s.converters, int_from_index=Bool()) == ("TypeError", "an integer is required")
assert raises(s.converters, index_or=Bool()) == ("TypeError", "an index please")
""")


# ----------------------------------------------------------------------------------------
# integers, strings, imports


@pytest.mark.parametrize("value", [0, 1, -1, 2**62, 2**63 - 1, 2**63, -(2**63), -(2**63) - 1, 2**64, 2**200 + 5, -(2**200), 10**60])
def test_integers(value):
    assert selftest().pyint(value) == value


def test_integers_from_objects():
    class Index:
        def __index__(self):
            return 2**100

    assert selftest().pyint(Index()) == 2**100
    assert selftest().pyint(True) == 1
    with pytest.raises(TypeError):
        selftest().pyint(1.0)


def test_strings():
    s = selftest()
    for text in ("", "abc", "\u00e4", "\u20ac\0", "\U0001f600x", "\ud800a"):
        assert s.code_points([ord(c) for c in text]) == text
    with pytest.raises((ValueError, SystemError)):
        s.code_points([0x110000])
    assert s.short_repr("a" * 200, 10) == "'aaaaaaaaa"
    assert s.short_repr([1], 10) == "[1]"


def test_entry_points():
    s = selftest()
    assert s.entry_point("os.path:join") is sys.modules["os"].path.join
    with pytest.raises(ModuleNotFoundError):
        s.entry_point("nowhere_at_all:x")
    with pytest.raises(AttributeError):
        s.entry_point("os:nothing")


# ----------------------------------------------------------------------------------------
# references


def test_references():
    s = selftest()

    class Thing:
        def __add__(self, other):
            return other

        def __mul__(self, other):
            raise ValueError(other)

    a, b = Thing(), Thing()
    before = sys.getrefcount(a), sys.getrefcount(b), sys.getrefcount(None)
    for _ in range(500):
        assert s.binary("add", a, b) is b
        for f in (lambda: s.binary("mul", a, b), lambda: s.binary("sub", a, b), lambda: s.math("gcd", a, b),
                  lambda: s.unary("neg", a), lambda: s.store("d", a), lambda: s.compare("lt", a, b)):
            with pytest.raises((TypeError, ValueError)):
                f()
        s.describe(a)
        s.call_method(a, "__add__", b)
        s.call_method(a, "nothing", b)
    after = sys.getrefcount(a), sys.getrefcount(b), sys.getrefcount(None)
    assert after[:2] == before[:2]
    assert abs(after[2] - before[2]) < 100 or sys.version_info >= (3, 12)


def test_memory_stays():
    s = selftest()

    def work(n):
        for i in range(n):
            s.binary("add", 10**30, i)
            s.pyint(10**40 + i)
            s.code_points([65, 0x1F600])
            s.load("D", bytes(16))
            s.store("D", 1j)
            s.short_repr([i], 100)
            try:
                s.raise_core("ValueError", "some text")
            except ValueError:
                pass
            try:
                s.argmax(nope=i)
            except TypeError:
                pass

    work(20_000)
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    work(100_000)
    grown = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before
    assert grown < 1000, f"{grown} KiB more"
