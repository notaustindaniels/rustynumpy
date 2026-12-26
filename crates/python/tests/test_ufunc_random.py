"""Random calls of ufuncs and their methods, right and wrong ones, with both libraries."""

import random

import pytest
from conftest import same_line

# Functions whose results do not depend on the vector instructions of the processor.
ONE = "sqrt negative absolute isnan signbit rint floor square invert logical_not positive".split()
TWO = """add subtract multiply divide floor_divide remainder maximum fmin logical_and logical_or
bitwise_and bitwise_xor left_shift copysign heaviside gcd nextafter""".split()
COMPARE = ["less", "equal", "greater_equal", "not_equal"]
PAIRS = ["modf", "frexp", "divmod"]
NUMBERS = "? i1 u1 i2 u4 i8 u8 e f d F D >i4 >f8".split()

# Classes that take part in calls and write down what they are asked.
CLASSES = r"""
log = []
inf, nan = float("inf"), float("nan")
class Wraps(np.ndarray):
    __array_priority__ = 2
    def __array_wrap__(self, a, context=None, return_scalar=False):
        names = context and (context[0].__name__, [type(x).__name__ for x in context[1]], context[2])
        log.append((type(a).__name__, names, return_scalar))
        return a if return_scalar else a.view(Wraps)
class Plain(np.ndarray): pass
class Refuses(np.ndarray): __array_ufunc__ = None
def takes(name, result, bases):
    def f(self, ufunc, method, *args, **kwargs):
        args = [type(x).__name__ for x in args]
        log.append((name, ufunc.__name__, method, args, sorted((k, type(v).__name__) for k, v in kwargs.items() if k != "dtype")))
        return result
    return type(name, bases, {"__array_ufunc__": f})
Declines = takes("Declines", NotImplemented, (object,))
Answers = takes("Answers", 7, (Declines,))
Array = takes("Array", "array", (np.ndarray,))
class Converts:
    def __array__(self, dtype=None, copy=None): log.append("array"); return np.array([1, 2, 3])
def under(function, **modes):
    with np.errstate(**modes): return function()
""".strip("\n")

DTYPES = "None 'f4' 'f8' 'i8' 'D' '>i4' 'x' 'M8[s]' 'V4' float bool 5".split()
SIGNATURES = """'dd->d' 'd->d' 'd' '' 5 (None,) ('d',) (None,None,'f4') ('f8',None) (None,None,None)
('>i4',None) ['d','d'] b'dd->d'""".split()
MASKS = """True False np.array(True) [True] [True,False,True] np.zeros(3) [1,0,1] Answers()
np.array([1,0,1],'i1') np.array(1.0)""".split()
KEYWORDS = {
    "casting": "'no' 'equiv' 'safe' 'same_kind' 'unsafe' 'bad' None 5".split(),
    "order": "'C' 'F' 'A' 'k' None 'X' 5".split(),
    "subok": "True False 0 None".split(),
}
AXES = "0 -1 1 None () (0,) (0,1) (0,0) 5 -7 'a' 1.0 [0] np.array(0) (0,'a') (9,'a') 2**40".split()
INDICES = """[0] [0,1] [0,2,1] [] 0 [[0]] [0.5] np.array([0,1],'u8') np.array([0.0]) np.array([0,2],'i1')
[5] [-1] np.array([[0,1]]) np.array(0) (0,1)""".split()
START = "0 1 None 5 2.5 1j np.array(3)".split()
KEEP = "True False 1 0 None 'a' 1.5".split()


def array(r, shape):
    """An array of random layout."""
    size = 1
    for length in shape:
        size *= length
    dtype = r.choice(NUMBERS)
    values = [0, 1, 2, 7, 63, 100, 127]
    if dtype not in ("u1", "u4", "u8", "?"):
        values += [-1, -7, -128]
    if dtype in ("e", "f", "d", "F", "D", ">f8"):
        values += [-0.0, 2.5, -3.75, "inf", "-inf", "nan", "5e-324"]
    text = f"np.array([{','.join(str(r.choice(values)) for _ in range(size))}],'{dtype}').reshape({shape})"
    if shape:
        text += r.choice(["", "", "", "[::-1]", ".T", ".copy('F')"])
    if r.random() < 0.08:
        text += f".view({r.choice(['Wraps', 'Plain', 'Array', 'Refuses'])})"
    return text


def operand(r, shape):
    kind = r.random()
    if kind < 0.7:
        return array(r, shape if r.random() < 0.7 else r.choice([shape[1:], (), (1,)]))
    if kind < 0.93:
        return r.choice("1 0 -1 300 -129 2**31 2**63 1.5 -0.0 1e300 inf 2+3j True".split())
    return r.choice("[] [1,2,3] [[1,2],[3]] Answers() Converts() (1.5,2)".split())


def output(r, shape):
    if r.random() < 0.25:
        return r.choice("None ... 5 (None,) () [None] (...,) (None,None) Answers()".split())
    return array(r, shape if r.random() < 0.85 else (2,))


def keywords(r, shape, outputs=1):
    found = {}
    if r.random() < 0.35:
        found["out"] = output(r, shape)
        if outputs == 2 and r.random() < 0.8:
            found["out"] = f"({found['out']},{output(r, shape)})"
    # Without outputs the unselected elements are not defined.
    if r.random() < 0.4 and "np.array" in found.get("out", "") and outputs == 1:
        found["where"] = r.choice(MASKS)
    if r.random() < 0.15:
        found["dtype"] = r.choice(DTYPES)
    if r.random() < 0.08:
        found[r.choice(["signature", "sig"])] = r.choice(SIGNATURES)
    for name, values in KEYWORDS.items():
        if r.random() < 0.09:
            found[name] = r.choice(values)
    if r.random() < 0.02:
        found[r.choice(["axis", "axes", "keepdims", "foo", "initial"])] = "None"
    return found


def call(r):
    shape = r.choice([(), (3,), (3,), (0,), (17,), (2, 3), (3, 3), (1, 3), (2, 1, 3)])
    kind = r.random()
    if kind < 0.15:
        name, args, found = r.choice(ONE), [operand(r, shape)], keywords(r, shape)
    elif kind < 0.45:
        name, args = r.choice(TWO), [operand(r, shape), operand(r, shape)]
        found = keywords(r, shape)
    elif kind < 0.5:
        # Two integers may need the loop for objects.
        name, args = r.choice(COMPARE), [array(r, shape), operand(r, shape)]
        found = keywords(r, shape)
        # NumPy crashes if the other integer is out of range then.
        found.pop("where", None)
    elif kind < 0.57:
        name = r.choice(PAIRS)
        args = [operand(r, shape) for _ in range(1 + (name == "divmod"))]
        found = keywords(r, shape, 2)
    elif kind < 0.65:
        other = r.choice([(), (2,), (1, 3)])
        name, args = r.choice(TWO) + ".outer", [operand(r, shape), operand(r, other)]
        found = keywords(r, shape + other)
    else:
        method = r.choice(["reduce", "reduce", "accumulate", "reduceat"])
        name, args = f"{r.choice(TWO + ['sqrt', 'divmod'])}.{method}", [operand(r, shape)]
        if method == "reduceat":
            args.append(r.choice(INDICES))
        found = {"axis": r.choice(AXES)} if r.random() < 0.6 else {}
        if r.random() < 0.25:
            found["dtype"] = r.choice(DTYPES)
        if r.random() < 0.25:
            found["out"] = output(r, shape[1:] if method == "reduce" else shape)
        if method == "reduce":
            for key, values in ("keepdims", KEEP), ("initial", START), ("where", MASKS):
                if r.random() < 0.15:
                    found[key] = r.choice(values)
    if r.random() < 0.05 and found:
        args.append(found.pop(next(iter(found))))
    return f"np.{name}({','.join(args + [f'{k}={v}' for k, v in found.items()])})"


AT_INDICES = """0 -1 1 [0,1] [0,0,1] [2,2,2,0] [] [5] np.array([0,2],'u1') np.array([[0,1],[1,1]]) ...
None slice(None) slice(None,None,2) slice(5,0,-1) (0,1) ([0,1],[1,1]) ([0,1],slice(None)) (...,[0,0])
(slice(None),[0,0]) [True,False,True] np.array([True,False,True]) (None,[0,0]) (0,[0,0]) 'a' 1.5
[0.5] {} (0,0,0,0)""".split()


def at(seed):
    """A call of `ufunc.at` for an array `x`, and the array."""
    r = random.Random(seed)
    shape = r.choice([(), (3,), (3,), (3,), (0,), (17,), (2, 3), (3, 3), (3, 2, 3)])
    name = r.choice(TWO + ONE + COMPARE + ["modf", "divmod"])
    x = array(r, shape) if r.random() < 0.95 else operand(r, shape)
    index = r.choice(AT_INDICES)
    args = ["x", index]
    if (name in TWO + COMPARE + ["divmod"]) != (r.random() < 0.03):
        shapes = [(), (), (1,), (2,), (4,), shape, (2, 2)]
        if "[[" in index:
            # NumPy reads behind the end of a second operand with one dimension here.
            shapes = [(), (1,), (2, 2)]
        second = operand(r, r.choice(shapes))
        args.append("x" if r.random() < 0.05 else second)
    return x, f"np.{name}.at({','.join(args)})"


def example(seed):
    r = random.Random(seed)
    text = call(r)
    if r.random() < 0.15:
        mode, kind = r.choice(["ignore", "raise"]), r.choice(["all", "over", "under", "invalid", "divide"])
        text = f"under(lambda: {text},{kind}='{mode}')"
    return text


@pytest.mark.parametrize("seed", range(40))
def test_random_calls(seed):
    for number in range(1000 * seed, 1000 * seed + 25):
        line = example(number)
        try:
            same_line(f"{CLASSES}\n;; ({line}, log)")
        except AssertionError as error:
            raise AssertionError(line) from error


@pytest.mark.parametrize("seed", range(400))
def test_random_at(seed):
    x, call = at(seed)
    text = f"""{CLASSES}
x = {x}
try: result = {call}
except Exception as error: result = type(error).__name__, str(error)"""
    same_line(f"{text}\n;; (result, x, log)")
