"""Random arrays of random layouts, and random operations on them, with both libraries."""

import random

import pytest
from conftest import same_line

NUMBERS = "? b B h H i I l L q Q e f d F D".split()
STRUCTURES = [
    "[('a','i4'),('b','S3')]",
    "[('x','f8'),('y','(2,)i2')]",
    "{'names':['p','q'],'formats':['i1','>f8'],'offsets':[0,1],'itemsize':9}",
]
ORDERS = ["", "'C'", "'F'", "'A'", "'K'", "order='F'", "'z'"]


def pick(r, *choices):
    return r.choice(choices)


def array(r):
    """Statements that make an array `a`, and its number of axes."""
    ndim = pick(r, 0, 1, 1, 2, 2, 2, 3, 4)
    shape = tuple(pick(r, 0, 1, 1, 2, 3, 4, 5) for _ in range(ndim))
    size = 1
    for length in shape:
        size *= length
    if r.random() < 0.15:
        text = f"a=np.zeros({shape},{r.choice(STRUCTURES)})"
    else:
        values = [pick(r, 0, 1, 2, -1, -128, 255, 2**31 - 1, 2**62) for _ in range(size)]
        text = f"a=np.array({values},'i8').astype({r.choice(NUMBERS)!r}).reshape({shape})"
    for _ in range(pick(r, 0, 1, 1, 2, 3)):
        change = pick(r, "T", "copy('F')", "[::2]", "[::-1]", "[...,::2]", "[...,None]", "S", "read-only")
        if change == "S":
            text += ";; class S(np.ndarray): pass;; a=a.view(S)"
        elif change == "read-only":
            text += ";; a.flags.writeable=False"
        elif change[0] != "[":
            text += f";; a=a.{change}"
        elif change == "[...,None]" or ndim > ("..." in change):
            ndim += change == "[...,None]"
            text += f";; a=a{change}"
    return text, ndim


def index(r, ndim):
    def part():
        kind = r.randrange(9)
        if kind < 3:
            return str(r.randrange(-4, 4))
        if kind < 6:
            bounds = [pick(r, "", str(r.randrange(-6, 7))) for _ in range(2)]
            return ":".join(bounds) + pick(r, "", ":-1", ":2", ":-3", f":{2**62}", f":{-2**63}")
        return pick(r, "None", "...", "...", "np.array(1)", "1.0", "'a'", "2**70", "np.array(-1,'i1')")

    return ",".join(part() for _ in range(pick(r, 1, 1, 2, 3, ndim or 1, ndim + 1)))


def lengths(r, count):
    return ",".join(str(pick(r, -1, 0, 1, 1, 2, 2, 3, 4, 6, 8, 12)) for _ in range(count))


def operation(r, text, ndim):
    order = r.choice(ORDERS)
    number = lambda *range: r.randrange(*range)  # noqa: E731
    value = pick(r, "0", "1", "a", "a.T", "a[...,::-1]", "np.arange(3)", "'12'", "-1", "300")
    # The messages for lists in place of numbers belong to the creation of arrays.
    items = value if ndim == 0 else pick(r, value, value, "[1,2]", "[]")
    # NumPy writes some values to the real part of read-only arrays.
    part = pick(r, "real", "real", "imag") if "writeable=False" not in text else "flat"
    dtype = pick(r, *NUMBERS, "V8", "V16", "S4", "S", "U", "i4,i4", "(2,)i2", "c8")
    axes = r.sample(range(ndim), ndim)
    return pick(
        r,
        f"a[{index(r, ndim)}]",
        f"a[{index(r, ndim)}]",
        f"a[{index(r, ndim)}]={items};; a",
        f"a[{index(r, ndim)}]={items};; a",
        f"a.flat={items};; a",
        f"a.flat={items};; a",
        f"a.{part}={value};; a",
        f"a.{part}={value};; a",
        f"a.reshape([{lengths(r, number(4))}],{order.replace('order=', '') or None})",
        f"a.ravel({order})",
        f"a.flatten({order})",
        f"a.copy({order})",
        f"a.tobytes({order})",
        f"a.view({dtype!r})",
        f"a.getfield({dtype!r},{number(-1, 9)})",
        f"a.getfield({dtype!r},{number(-1, 9)}).tobytes()",
        f"a.item({lengths(r, pick(r, 0, 1, 1, ndim))})",
        "a.tolist()",
        f"a.squeeze({pick(r, '', '0', '1', '-1', '(0,1)', '()', '(0,0)')})",
        f"a.transpose({axes})",
        f"a.swapaxes({number(-ndim - 1, ndim + 1)},{number(-ndim - 1, ndim + 1)})",
        f"a.byteswap({pick(r, '', 'True')}).tobytes();; a.tobytes()",
        f"a._set_shape([{lengths(r, number(1, 4))}]);; a",
        f"a._set_dtype({dtype!r});; a",
        f"a=a.copy({pick(r, '', repr('F'))});; a.resize([{lengths(r, number(4)).replace('0', '5')}]);; a",
        f"b=a.view();; b.setflags({lengths(r, number(3)).replace('-', '')});; b.flags",
        f"a{pick(r, '==', '!=')}{pick(r, repr('x'), 'np.array([' + repr('a') + ',' + repr('b') + '])')}",
        f"a.strides=[{lengths(r, ndim)}];; a",
        "memoryview(a).tobytes()",
        "a.__array_interface__['strides'], a.__array_interface__['descr'], a.nbytes, a.flags.num",
        "np.ndarray(1).__setstate__(a.__reduce__()[2])",
    )


def example(seed):
    r = random.Random(seed)
    text, ndim = array(r)
    return f"{text};; {operation(r, text, ndim)}"


@pytest.mark.parametrize("seed", range(40))
def test_random_operations(seed):
    for number in range(1000 * seed, 1000 * seed + 25):
        line = example(number)
        try:
            same_line(line)
        except AssertionError as error:
            raise AssertionError(line) from error
