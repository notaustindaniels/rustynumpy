"""Operators and comparisons of scalars."""

import pytest

from conftest import lines, same, same_items, same_line

# `longdouble` has another precision than in NumPy: see `test_longdouble`.
NAMES = """bool int8 uint8 int16 uint16 int32 uint32 int64 uint64 longlong ulonglong float16 float32 float64
complex64 complex128""".split()
BINARY = ["+", "-", "*", "/", "//", "%", "**", "@", "<<", ">>", "&", "|", "^", "<", "<=", "==", "!=", ">", ">="]


def operate(name, others, operator):
    """Every value of one type with values of the others, in both orders."""
    from shown import observe
    import itertools, operator as module

    functions = {
        "+": module.add, "-": module.sub, "*": module.mul, "/": module.truediv, "//": module.floordiv, "%": module.mod,
        "**": module.pow, "@": module.matmul, "<<": module.lshift, ">>": module.rshift, "&": module.and_, "|": module.or_,
        "^": module.xor, "<": module.lt, "<=": module.le, "==": module.eq, "!=": module.ne, ">": module.gt, ">=": module.ge,
        "divmod": divmod,
    }

    def values(name):
        t = getattr(np, name)
        if name == "bool":
            return [t(0), t(1)]
        if issubclass(t, np.integer):
            info = np.iinfo(t)
            return [t(x) for x in (0, 1, 3, 7, int(info.max), int(info.min))] + ([t(-1), t(-5)] if info.min else [])
        numbers = [0.0, -0.0, 1.0, -2.5, 3.0, float("inf"), float("nan"), 1e30 if t().itemsize > 4 else 512]
        if issubclass(t, np.complexfloating):
            return [t(complex(a, b)) for a, b in ((0, 0), (1, 2), (-2.5, 0.5), (0, 1), (float("inf"), 0), (float("nan"), 1))]
        return [t(x) for x in numbers]

    f = functions[operator]
    found = []
    for other in others:
        for a, b in itertools.product(values(name), values(other)):
            found.append((f"{a!r} {operator} {b!r}", observe(f, a, b)))
    return found


@pytest.mark.parametrize("operator", [*BINARY, "divmod"])
@pytest.mark.parametrize("name", NAMES)
def test_types(name, operator):
    same_items(operate, name, NAMES, operator)


@pytest.mark.parametrize("operator", [*BINARY, "divmod"])
@pytest.mark.parametrize("name", NAMES)
def test_python(name, operator):
    """Python's numbers, other objects and arrays on either side."""

    def operate(name, operator):
        from shown import observe

        t = getattr(np, name)
        others = [0, 1, -1, 2, 3, 7, 127, 128, 255, 256, -129, 2**31, 2**63, 2**64, -(2**63) - 1, 10**400, 0.0, 1.5, -2.5, 1e300,
                  float("inf"), float("nan"), 1j, 2 + 1j, True, False, None, "a", "1", b"a", [1, 2], (1, 2), [], np.array(2),
                  np.array([1, 2]), np.array([1.5, 2]), object, {}, type("Int", (int,), {})(5), type("Float", (float,), {})(2.5),
                  np.str_("a"), np.bytes_(b"a"), np.array((1, 2.0), "i4,f8")[()], Ellipsis, slice(1)]
        found = []
        for value in (0, 1, 3):
            x = t(value)
            for i, y in enumerate(others):
                for order in ("xy", "yx"):
                    code = f"divmod({order[0]}, {order[1]})" if operator == "divmod" else f"{order[0]} {operator} {order[1]}"
                    found.append(((value, i, repr(y)[:20] if i < 32 else i, order), observe(lambda: eval(code, {"x": x, "y": y}))))
        return found

    same_items(operate, name, operator)


@pytest.mark.parametrize("name", NAMES)
def test_unary(name):
    def operate(name):
        from shown import observe

        t = getattr(np, name)
        numbers = [0, 1, 5] if name == "bool" else [0, 1, 5, 100]
        if issubclass(t, np.integer):
            info = np.iinfo(t)
            numbers += [int(info.min), int(info.max)]
        if issubclass(t, np.inexact):
            numbers += [-0.0, 1.5, -2.7, float("inf"), float("nan"), -float("inf"), 1024]
        if issubclass(t, np.complexfloating):
            numbers += [3 + 4j, -1j, complex(-0.0, 0.0), complex("nan+infj"), 1e30 + 1e30j]
        found = []
        for number in numbers:
            x = t(number)
            for code in ("-x", "+x", "abs(x)", "~x", "bool(x)", "int(x)", "float(x)", "complex(x)", "not x", "hash(x)",
                         "x.__index__()", "[0, 1, 2, 3, 4, 5][x]", "pow(x, 2, 3)", "pow(2, x, 3)", "pow(x, 2, None)",
                         "round(x)", "round(x, 1)", "import_math().floor(x)", "import_math().trunc(x)", "import_math().sqrt(x)"):
                if code == "hash(x)" and number != number:
                    continue
                import_math = lambda: __import__("math")
                found.append(((repr(number), code), observe(lambda: eval(code, {"x": x, "import_math": import_math}))))
        return found

    same_items(operate, name)


@pytest.mark.parametrize("operator", [*BINARY, "divmod"])
def test_longdouble(operator):
    """Values with small numbers, for which the precision does not matter. The types differ: here,
    `longdouble` is as good as `float64`, and mixes with complex numbers like that."""

    def operate(names, operator):
        from shown import observe

        def plain(x):
            if isinstance(x, tuple):
                return [plain(i) for i in x]
            if isinstance(x, (np.inexact, np.ndarray)):
                return repr(x.astype("D").tolist())
            return x

        found = []
        for t in (np.longdouble, np.clongdouble):
            for other in names:
                u = getattr(np, other)
                for a in (1, 2, 0):
                    for b in (1, 4, 0):
                        for x, y in ((t(a), u(b)), (u(b), t(a)), (t(a), b), (b, t(a)), (t(a), float(b)), (t(a), np.array([b]))):
                            code = "divmod(x, y)" if operator == "divmod" else f"x {operator} y"
                            found.append(((str(t), other, a, b), observe(lambda: plain(eval(code, {"x": x, "y": y})))))
        return found

    same_items(operate, [*NAMES, "longdouble", "clongdouble"], operator)


@pytest.mark.parametrize("name", ["int8", "int64", "uint64", "float16", "float32", "float64", "complex64", "complex128"])
def test_random(name):
    """The same bits as in NumPy, for all kinds of numbers."""

    def operate(name):
        import random, struct, warnings as w

        w.simplefilter("ignore")
        rng = random.Random(name)
        t = np.dtype(name)
        parts = 2 if t.kind == "c" else 1
        code = {1: "b", 2: "e", 4: "f", 8: "d"}[t.itemsize // parts] if t.kind in "fc" else {"int8": "b", "int64": "q", "uint64": "Q"}[name]
        numbers = []
        for _ in range(300):
            values = struct.unpack(f"{parts}{code}", rng.randbytes(t.itemsize))
            numbers.append(t.type(complex(*values) if parts == 2 else values[0]))
        numbers += [t.type(rng.uniform(-100, 100)) for _ in range(300)] if t.kind in "fc" else [t.type(rng.randint(0, 20)) for _ in range(300)]
        found = []
        for _ in range(4000):
            a, b = rng.choice(numbers), rng.choice(numbers)
            for f in ((lambda: a + b), (lambda: a - b), (lambda: a * b), (lambda: a / b), (lambda: a // b), (lambda: a % b), (lambda: a**b), (lambda: abs(a))):
                try:
                    x = f()
                    # The sign of NaN says nothing.
                    found.append("nan" if x != x else x.tobytes())
                except (TypeError, ValueError) as e:
                    found.append(str(e))
        return found

    same(operate, name)


@lines(r"""
with np.errstate(all='raise'): a=np.float64(1)/0
with np.errstate(all='raise'): a=np.int8(127)+np.int8(1)
with np.errstate(all='raise'): a=np.int8(1)//np.int8(0)
with np.errstate(divide='ignore'): a=np.int8(1)//np.int8(0)
with np.errstate(over='ignore'): a=np.int8(127)+np.int8(1), np.float32(1e38)*np.float32(10)
with np.errstate(all='raise'): a=np.float32(1e-30)*np.float32(1e-30)
with np.errstate(under='warn'): a=np.float32(1e-30)*np.float32(1e-30)
with np.errstate(all='raise'): a=np.float64('inf')-np.float64('inf')
with np.errstate(all='raise'): a=np.float64(1e300)**2
with np.errstate(all='raise'): a=-np.int8(-128)
with np.errstate(all='raise'): a=abs(np.int8(-128))
with np.errstate(all='raise'): a=-np.uint8(5)
with np.errstate(all='raise'): a=np.complex64(1)/0
b=[];; import contextlib;; f=lambda *a: b.append(a);; c=np.errstate(over='call', call=f) if 0 else None
-np.uint8(5), -np.uint8(0), -np.int8(-128), abs(np.int8(-128))
np.int8(-128)//np.int8(-1), np.int8(-128)%np.int8(-1), divmod(np.int8(-128),np.int8(-1))
np.int64(-2**63)//np.int64(-1), divmod(np.int64(-2**63),np.int64(-1)), np.int64(-7)//2, np.int64(-7)%2, divmod(np.int64(7),-2)
np.int8(1)<<np.int8(7), np.int8(1)<<np.int8(8), np.int8(1)<<np.int8(-1), np.int8(-1)>>np.int8(9), np.uint8(255)>>8, np.int64(1)<<64
np.int8(2)**np.int8(-1)
np.int8(2)**-1
2**np.int8(-1)
np.int8(0)**0, np.int8(2)**7, np.int8(3)**np.int8(5), np.int8(1)**np.uint8(200), np.uint64(2)**63
np.float64(2)**np.int8(-1), np.float64(-8)**(1/3), np.float64(0)**-1, np.float64(-1)**np.float64('inf')
np.complex128(0)**0, np.complex128(0)**-1, np.complex128(1j)**2, np.complex64(1+1j)**0.5, np.complex128(2)**3
np.float64(1)//0, np.float64(1)%0, divmod(np.float64(1),0), np.float64(0)//0, np.float64(-1)%np.float64('inf'), np.float64(1)//np.float64('-inf')
np.complex64(1)//1
np.complex64(1)%1
divmod(np.complex64(1),1)
np.int8(1)+1000
np.uint8(1)+-1
np.int8(1)==1000, np.int8(1)<1000, np.uint8(1)>-1, np.uint8(1)==-1, np.int64(1)<2**70, np.uint64(5)<-1, 1000>np.int8(1), 1000==np.int8(1)
np.int8(1)*1.5, np.float32(1)*1.5, np.float16(1)+1e10, np.float32(1)+1e300, np.int64(1)+1.5, np.bool(1)+1, np.bool(1)+1.5, np.float32(1)+1j, np.bool(1)+True
np.int8(1)+True, np.uint8(255)+True, True+np.uint8(255), np.float32(3)+np.True_, np.True_+np.True_, np.True_*np.False_
np.True_-np.True_
-np.True_
np.True_&True, True&np.True_, np.True_|False, np.True_^True, np.True_&1, np.True_&np.int8(3), ~np.True_
np.True_&None
np.True_&'a'
np.float32(0.1)==0.1, np.float32(0.1)==np.float64(0.1), np.float32(0.1)<0.1, np.float16(0.1)==0.1
np.uint64(2**64-1)==np.int64(-1), np.uint64(2**64-1)>np.int64(-1), np.int64(-1)<np.uint64(0), np.uint64(2**63)==2.0**63, np.int64(2**53+1)==np.float64(2**53)
np.uint64(2**64-1)+np.int64(1), np.uint64(1)+np.int8(1), np.uint32(1)+np.int32(1), np.uint8(1)+np.int8(1), np.int16(1)+np.float16(1), np.int8(1)+np.float16(1), np.int32(1)+np.float32(1), np.int64(1)+np.complex64(1)
np.float64(1)+None
np.float64(1)+'a'
'a'+np.float64(1)
np.float64(1)<None
np.float64(1)<'a'
np.float64(1)==None, np.float64(1)!=None, np.float64(1)=='a', np.int8(1)=='1', np.float64(1)==object
[1,2]*np.int8(3), np.int8(3)*[1,2], np.int64(2)*'ab', 'ab'*np.int64(2), (1,)*np.uint8(3), b'a'*np.int16(2)
[1,2]*np.float64(3)
'a'*np.float64(3)
[1,2]*np.True_
[1,2]+np.int8(3), np.int8(3)+(1,2)
np.array([1,2])+np.int8(3), np.int8(3)+np.array([1,2]), np.array([1,2],'i1')*np.int64(3), np.float64(2)**np.array([1,2]), np.int64(3)>np.array([1,5])
import decimal, fractions;; fractions.Fraction(1,2)+np.float64(1), np.float64(1)+fractions.Fraction(1,2)
import decimal;; np.float64(1)+decimal.Decimal(1)
import decimal;; np.float64(1)<decimal.Decimal(2), np.int64(1)==decimal.Decimal(1), decimal.Decimal(1)==np.int64(1)
class A:\n  def __radd__(self,o): return 'r'\n  def __add__(self,o): return 'a';; np.float64(1)+A(), A()+np.float64(1), np.int8(1)+A(), np.bool(1)+A(), np.str_('a').__class__
class A:\n  __array_ufunc__=None\n  def __radd__(self,o): return 'r'\n  def __gt__(self,o): return 'gt';; np.float64(1)+A(), np.float64(1)<A(), np.complex64(1)+A()
class A:\n  __array_ufunc__=None;; np.float64(1)+A()
class A:\n  __array_priority__=100\n  def __radd__(self,o): return 'r'\n  def __rsub__(self,o): return 's';; np.float64(1)+A(), np.int8(3)-A()
class A:\n  __array_priority__=-100\n  def __radd__(self,o): return 'r';; np.float64(1)+A()
class A:\n  def __array_ufunc__(self,*a,**k): return a[1:3]+(len(a),);; np.float64(1)+A(), type(A()*np.float64(1)) if 0 else 0
class A(np.float64):\n  def __radd__(self,o): return 'r';; np.float64(1)+A(2), A(2)+np.float64(1), np.float32(1)+A(2), 1.0+A(2)
class A(np.float64):\n  def __add__(self,o): return 'a';; A(2)+1, 1+A(2), np.float64(1)+A(2)
class A(np.float64): pass;; type(A(1)+A(1)).__name__, type(A(1)+1).__name__, type(-A(1)).__name__, A(1)+A(2), type(np.float64(1)+A(2)).__name__
class A(np.int64): pass;; type(A(1)+A(1)).__name__, A(3)//A(2), A(1)==1, type(1+A(1)).__name__
class A(int):\n  def __radd__(self,o): return 'r';; np.int64(1)+A(2), np.float32(1)+A(2)
class A(int): pass;; np.int8(1)+A(2), np.int8(1)+A(1000)
class A(int): pass;; np.int8(1)+A(100), A(100)+np.int8(1), type(np.int8(1)+A(2)).__name__
class A(float): pass;; np.float32(1)+A(2.5), A(2.5)+np.float32(1), np.int8(1)*A(0.5)
class A(complex): pass;; np.float32(1)+A(2.5), np.int8(1)*A(1j)
class A(np.ndarray): pass;; type(np.float64(1)+np.arange(2).view(A)).__name__, type(np.arange(2).view(A)+np.float64(1)).__name__
pow(np.int64(2),3,5)
pow(np.float64(2),3,5)
pow(2,np.int64(3),5)
np.float64(1).__add__(2), np.float64(1).__add__('a'), np.float64(1).__radd__(2), np.int8(1).__radd__(1000) if 0 else 0, np.float64(1).__eq__('a') if 0 else 0
np.float64(1).__add__(None)
np.int8(5).__rsub__(7), np.int8(5).__rpow__(2), np.float32(2).__rtruediv__(1), np.int8(5).__rdivmod__(17)
x=np.float64(1);; x+=1;; x-=np.int8(3);; x*=2;; x/=4;; x**=2;; x//=1;; x%=5;; x
x=np.int8(5);; x<<=1;; x|=1;; x&=7;; x^=2;; x>>=1;; x
np.float16(1)/np.float16(3), np.float16(65504)+np.float16(100), np.float16(1e-7)/2, np.float16(2)**0.5, np.float16(5)%np.float16(3)
sum([np.float64(1),np.float64(2)]), sum(np.float32([1,2,3])), max(np.int8(1),np.int8(5)), sorted([np.float64(3),1,np.int8(2)])
np.int64(5)/np.int64(2), np.int8(5)/np.int8(2), np.bool(1)/np.bool(1), np.int8(1)/0, np.int8(0)/np.int8(0), np.int64(2**62)/3
np.bool(1)//np.bool(1), np.bool(1)%np.bool(1), np.bool(1)**np.bool(1), divmod(np.bool(1),np.bool(1)), np.bool(1)<<np.bool(1)
np.longdouble(1)+2**70, np.longdouble(1)+0.5, np.longdouble(1)+np.float64(1), np.longdouble(1)*np.int64(3), np.longdouble(3)//2, np.clongdouble(1)+1j
np.float64(1)+np.longdouble(1), np.float32(1)+np.longdouble(1), np.int8(1)+np.longdouble(1), 1+np.longdouble(1), np.complex64(1)+np.float32(1)

# late: needs W-datetime
np.timedelta64(5,'D')+np.timedelta64(1,'h'), np.datetime64('2020')+np.timedelta64(1,'Y'), np.timedelta64(5,'D')*3, 3*np.timedelta64(5,'D'), np.timedelta64(5,'D')/np.timedelta64(1,'h')
np.timedelta64(5,'D')//np.timedelta64(2,'D'), divmod(np.timedelta64(5,'D'),np.timedelta64(2,'D')), np.timedelta64(5,'D')%np.timedelta64(2,'D'), -np.timedelta64(5), abs(np.timedelta64(-5))
np.datetime64('2020-01-02')-np.datetime64('2020-01-01'), np.datetime64('2020')<np.datetime64('2021'), np.datetime64('NaT')==np.datetime64('NaT')
np.datetime64('2020')+np.datetime64('2020')
np.timedelta64(5,'D')+5, np.int64(5)*np.timedelta64(5,'D'), np.float64(1.5)*np.timedelta64(4,'D')
bool(np.timedelta64(0)), bool(np.timedelta64(1)), int(np.timedelta64(5,'D')), bool(np.datetime64('2020'))

# late: needs F-object
np.float64(1)+object()
np.int8(1)+2**70, np.uint8(1)-2**70
""")
def test_line(line, late):
    same_line(line, late)


def at_the_limits(name, errors):
    """Operands around the limits of what is computed without a look at the processor's flags."""
    import itertools, operator

    t = getattr(np, name)
    if name.startswith("float"):
        tiny, smallest, largest = {
            "float32": (2.0**-126, 2.0**-149, 2.0**128 - 2.0**104),
            "float64": (2.0**-1022, 2.0**-1074, float.fromhex("0x1.fffffffffffffp+1023")),
        }[name]
        own = [t(x) for x in (0.0, -0.0, tiny, -tiny, 1.5 * tiny, smallest, largest, -largest, 1.0, 2.0, 0.5)]
        own += [t("inf"), t("nan")]
        others = [0.0, -0.0, 0.1, 0.5, 1e-40, 1e-320, 1e300, 1e39, float("inf"), float("nan")]
        others += [0, 1, -3, 2**24, 2**24 + 1, 2**53 + 1, 2**63, True]
        operators = "add sub mul truediv floordiv mod eq ne lt le gt ge".split()
        unary = [operator.neg, operator.pos, abs, bool, int, float]
    elif name == "bool":
        own, others = [np.True_, np.False_], [True, False, 1, 0, 1.0]
        operators = "and_ or_ xor eq ne lt le gt ge".split()
        unary = [operator.invert, operator.index, abs, bool, int, float]
    else:
        info = np.iinfo(name)
        low, high = int(info.min), int(info.max)
        own = [t(x) for x in (0, 1, 2, low, high, high - 1)]
        others = [0, 1, -1, 3, 127, 128, 255, 256, -128, -129, low, high, high + 1, low - 1, 1.5, -0.0, True]
        operators = "add sub mul truediv floordiv mod and_ or_ xor lshift rshift eq ne lt le gt ge".split()
        unary = [operator.neg, operator.pos, operator.invert, operator.index, abs, bool, int, float]
    found = []

    def see(name, f, *args):
        try:
            x = f(*args)
            result = type(x).__name__, "nan" if x != x else repr(x)
        except Exception as error:
            result = type(error).__name__, str(error)
        found.append((f"{name} {args}", result))

    with np.errstate(all=errors):
        for a in own + others:
            see("new", t, a)
        for a in own:
            for f in unary:
                see(f.__name__, f, a)
            if a == a:
                see("hash", hash, a)
        for a, b in itertools.product(own + others, repeat=2):
            if isinstance(a, np.generic) or isinstance(b, np.generic):
                for f in operators:
                    see(f, getattr(operator, f), a, b)
    return found


@pytest.mark.parametrize("errors", ["raise", "ignore"])
@pytest.mark.parametrize("name", "bool int8 uint8 int32 uint32 int64 uint64 float32 float64".split())
def test_limits(name, errors):
    same_items(at_the_limits, name, errors)


def after_errors():
    with np.errstate(all="ignore"):
        np.float64(1) / 0, np.float32(1e30) * 1e30, np.float64(1e-300) * np.float64(1e-300)
    with np.errstate(all="raise"):
        return np.float64(1) + 2.0, np.add(1.0, 2.0), np.float32(1e-30) * 2


def test_flags_are_not_left_behind():
    """An error that was reported, or ignored, must not show up in the next operation."""
    same(after_errors)
