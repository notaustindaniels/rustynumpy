"""How scalars look: `repr`, `str`, legacy modes, and the functions that write digits."""

import pytest

from conftest import lines, same, same_items, same_line

VALUES = """np.bool(1)|np.int8(-5)|np.uint64(2**64-1)|np.float16(0.1)|np.float16(65504)|np.float16(6e-8)|np.float32(0.1)|np.float32(1e10)|np.float32(1e16)
|np.float32(1.5e-5)|np.float32(16777216)|np.float64(0.1)|np.float64(1e15)|np.float64(1e16)|np.float64(1e-4)|np.float64(1e-5)|np.float64(-0.0)|np.float64(1/3)
|np.float64('nan')|np.float64('inf')|np.float32('-inf')|np.float64(5e-324)|np.float64(1.7976931348623157e308)|np.float64(123456789012345678)
|np.longdouble(1.5)|np.longdouble('inf')|np.longdouble(1e16)|np.complex64(1+2j)|np.complex64(0.1-0.2j)|np.complex128(1e16+1j)|np.complex128(complex('nan+infj'))|np.complex128(complex(0,-0.0))
|np.complex128(complex(-0.0,1))|np.complex64(1e-10j)|np.clongdouble(1+2j)|np.complex128(1j)|np.complex128(complex('-inf-nanj'))
|np.str_('a')|np.str_("a'b")|np.str_('é\\n')|np.str_('a\\0')|np.str_('')|np.str_('\\ud800')|np.bytes_(b'a')|np.bytes_(b'a\\0')|np.bytes_(b"'")|np.bytes_(b'\\xff')
|np.void(b'')|np.void(b'\\x00\\xff')|np.array((1,2.5),'i4,f8')[()]|np.array((1,(2.5,'x')),[('a','i4'),('b',[('c','f8'),('d','U1')])])[()]
|np.datetime64('2020-01-01')|np.datetime64('2020-01-01T10:20:30.123456789')|np.datetime64('NaT')|np.datetime64('NaT','D')|np.datetime64(5,'Y')|np.datetime64(5,'5D')
|np.timedelta64(5,'D')|np.timedelta64(5,'25s')|np.timedelta64('NaT')|np.timedelta64(3)|np.timedelta64(-1,'ns')
""".replace("\n", "").strip("|").split("|")


@pytest.mark.parametrize("legacy", [None, "1.13", "1.21", "1.25", "2.1", "2.2"])
def test_legacy(legacy):
    def texts(values, legacy):
        from shown import observe

        variable = sys.modules["numpy._core.printoptions"].format_options
        token = variable.set(variable.get() | {
            "legacy": {None: sys.maxsize, "1.13": 113, "1.21": 121, "1.25": 125, "2.1": 201, "2.2": 202}[legacy]})
        try:
            found = []
            for v in values:
                x = eval(v, {"np": np})
                found.append((v, [observe(lambda: repr(x)), observe(lambda: str(x)), observe(lambda: f"{x}"), observe(lambda: "%s" % (x,))]))
            return found
        finally:
            variable.reset(token)

    same_items(texts, VALUES, legacy)


def test_random_floats():
    """The shortest digits that identify the number in its own type."""

    def texts(seed):
        import random, struct

        rng = random.Random(seed)
        found = []
        for t, code, size in ((np.float16, "e", 2), (np.float32, "f", 4), (np.float64, "d", 8)):
            for _ in range(1500):
                x = t(struct.unpack(code, rng.randbytes(size))[0])
                y = t(rng.uniform(-1, 1) * 10 ** rng.randint(-4, 4))
                found += [str(x), repr(x), str(y)]
        for t, code in ((np.complex64, "f"), (np.complex128, "d")):
            for _ in range(500):
                z = t(complex(*(rng.uniform(-1, 1) * 10 ** rng.randint(-20, 20) for _ in "ab")))
                found += [str(z), repr(z)]
        return found

    same(texts, 5)


@pytest.mark.parametrize("name", ["scientific", "positional"])
def test_dragon4(name):
    def digits(name):
        from shown import observe
        import itertools

        f = getattr(np._core.multiarray, "dragon4_" + name)
        numbers = [np.float64(0.1), np.float32(1234.5678), np.float16(0.1), 1e23, np.float64("nan"), np.float64("-inf"), 0.0,
                   np.longdouble(2.5), np.float64(-1e-7), 12, np.int8(5), np.float64(123456.0)]
        options = {
            "precision": [None, 0, 3, 20],
            "unique": [True, False],
            "trim": ["k", ".", "0", "-"],
            "sign": [False, True],
            "min_digits": [None, 5],
        }
        options |= {"exp_digits": [None, 1, 4], "pad_left": [None, 5]} if name == "scientific" else {
            "fractional": [True, False], "pad_left": [None, 6], "pad_right": [None, 5]}
        found = []
        combinations = list(itertools.product(*options.values()))
        for number, values in itertools.product(numbers, combinations[::7]):
            kwargs = {k: v for k, v in zip(options, values) if v is not None}
            found.append(((repr(number), kwargs), observe(f, number, **kwargs)))
        return found

    same(digits, name)


@lines(r"""
from numpy._core.multiarray import dragon4_positional as f;; f(1.5), f(x=1.5), f(1.5, 3), f(1.5, None)
from numpy._core.multiarray import dragon4_positional as f;; f(1.5, trim='x')
from numpy._core.multiarray import dragon4_positional as f;; f(1.5, trim='')
from numpy._core.multiarray import dragon4_positional as f;; f(1.5, trim=5)
from numpy._core.multiarray import dragon4_positional as f;; f(1.5, trim=None)
from numpy._core.multiarray import dragon4_positional as f;; f(1.5, trim='kxx')
from numpy._core.multiarray import dragon4_scientific as f;; f(1.5, trim='--')
from numpy._core.multiarray import dragon4_scientific as f;; f(1.5, trim='\ud800')
from numpy._core.multiarray import dragon4_positional as f;; f(1.5, unique=False)
from numpy._core.multiarray import dragon4_positional as f;; f('a')
from numpy._core.multiarray import dragon4_positional as f;; f(1+2j)
from numpy._core.multiarray import dragon4_positional as f;; f()
from numpy._core.multiarray import dragon4_positional as f;; f(1.5, precision='a')
from numpy._core.multiarray import dragon4_positional as f;; f(1.5, nope=1)
from numpy._core.multiarray import dragon4_positional as f;; f(1e300, unique=False, precision=20000)
from numpy._core.multiarray import dragon4_positional as f;; f(np.array(1.5)), f(np.array([1.5]))
from numpy._core.multiarray import dragon4_scientific as f;; f(1.5), f(x=1.5), f(1.5, 3), f(np.float32(0.1)), f(1.5, 3, False, True, '0', 4, 3, 2)
from numpy._core.multiarray import dragon4_scientific as f;; f(1.5, fractional=True)
from numpy._core.multiarray import dragon4_scientific as f;; f(1.5, unique=False)
from numpy._core.multiarray import dragon4_scientific as f;; f(1.5, unique=False, precision=20000)
from numpy._core.multiarray import dragon4_positional as f;; f(2**70), f(True)
from numpy._core.multiarray import format_longfloat as f;; f(np.longdouble(1.5), 5), f(np.longdouble(2), 5), f(np.longdouble(1e10), 3)
from numpy._core.multiarray import format_longfloat as f;; f(1.5, 5)
from numpy._core.multiarray import format_longfloat as f;; f(np.longdouble(1.5))
from numpy._core.multiarray import format_longfloat as f;; f(np.longdouble(1.5), 'a')
from numpy._core.multiarray import format_longfloat as f;; f(x=np.longdouble(1.5), precision=5)
np.format_float_positional(np.float32(0.1)), np.format_float_scientific(np.float32(0.1)), np.format_float_positional(1234.5678, precision=2)
'%.3f' % np.float64(1.23456), '{:.2f}'.format(np.float32(1.23456)), '{:d}'.format(np.int8(5)), '{:x}'.format(np.uint8(255)), '{:>5}'.format(np.True_)
'{:.2f}'.format(np.complex64(1.23456)), '{:,}'.format(np.int64(1234567)), '{:e}'.format(np.float16(1234)), '{!r}'.format(np.float64(1))
'{:.2f}'.format(np.longdouble(1.23456)), '{:.2f}'.format(np.clongdouble(1.5)), '{:5}'.format(np.str_('a')), '{:5}'.format(np.datetime64('2020'))
'{:5}'.format(np.bytes_(b'a'))
'{:d}'.format(np.float64(1.5))
'{:.2f}'.format(np.str_('a'))
'{:.2f}'.format(np.datetime64('2020-01-01'))
'{:d}'.format(np.timedelta64(5,'D'))
class A(np.int8): pass;; class B(np.float32): pass;; class C(np.str_): pass;; class D(np.bytes_): pass;; class E(np.void): pass;; repr(A(5)), repr(B(5)), repr(C('a')), repr(D(b'a')), repr(E(b'a')), str(A(5)), str(B(5)), str(C('a'))
class A(np.uint64): pass;; repr(A(5)), '%s' % A(5), '%r' % A(5)
""")
def test_line(line, late):
    same_line(line, late)
