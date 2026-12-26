"""Random arrays of strings for the generators `gen_strings_*.py`."""

from golden import *  # must come before numpy
import numpy as np

# Few characters, so that searches find something: ASCII, others, and what str methods treat apart.
LETTERS = {
    "U": ["ab", "ab \t", "aB1_ ", "-+0 1", "a\xdf\xe9\u0130\u01c5 ", "\u4e2d\U0001f600a\u2028\n"],
    "S": ["ab", "ab \t", "aB1_ ", "-+0 1", "a\x80\xff\xe9 ", "\r\n\x0b\x1c ab"],
}


def strings(rng, kind, shape, width, letters=None):
    """Strings of all lengths up to `width`, some of them with embedded null characters."""
    if letters is None:
        letters = LETTERS[kind][rng.integers(len(LETTERS[kind]))]
    if rng.random() < 0.15:
        letters += "\0"
    size = int(np.prod(shape, dtype=int))
    codes = np.array([ord(c) for c in letters], "u4")[rng.integers(0, len(letters), (size, width))]
    lengths = rng.integers(0, width + 1, size)
    if rng.random() < 0.5:
        lengths = np.where(rng.random(size) < 0.6, width, lengths)
    codes[np.arange(width) >= lengths[:, None]] = 0
    if kind == "S":
        codes = codes.astype("u1")
    dtype = f"{kind}{width}"
    if width == 0:
        return np.zeros(shape, dtype)
    return np.frombuffer(codes.tobytes(), dtype).reshape(shape).copy()


def laid_out(rng, a):
    """The array in any memory layout, mostly the usual one."""
    if rng.random() < 0.4:
        return a.copy()
    names = [n for n in LAYOUTS if n != "broadcast"]
    out = LAYOUTS[names[rng.integers(len(names))]](a)
    return a.copy() if out is None else out


SHAPES = [(4,), (4,), (2, 3), (3,), (1,), (), (0,), (2, 0), (2, 1, 3)]


def shapes(rng, n):
    """`n` shapes that broadcast."""
    shape = SHAPES[rng.integers(len(SHAPES))]
    out = [shape]
    for _ in range(n - 1):
        other = list(shape)
        for i in range(len(other)):
            if rng.random() < 0.2:
                other[i] = 1
        out.append(tuple(other[rng.integers(0, len(other) + 1) if rng.random() < 0.3 else 0 :]))
    return [out[i] for i in rng.permutation(n)]


def width(rng):
    return int(rng.choice([1, 2, 3, 5, 8, 20], p=[0.15, 0.2, 0.25, 0.2, 0.15, 0.05]))


def operands(rng, kind, n, letters=None):
    """`n` arrays of strings of the same alphabet that broadcast; the first ones are longer."""
    if letters is None:
        letters = LETTERS[kind][rng.integers(len(LETTERS[kind]))]
    widths = sorted((width(rng) for _ in range(n)), reverse=True)
    return [
        laid_out(rng, strings(rng, kind, shape, w, letters))
        for shape, w in zip(shapes(rng, n), widths)
    ]


def integers(rng, shape, low, high):
    """Integers of any type as an array, or as a plain number."""
    if rng.random() < 0.4:
        return int(rng.integers(low, high))
    types = "bhil" + ("BHI" if low >= 0 else "")
    dtype = types[rng.integers(len(types))]
    if rng.random() < 0.5:
        shape = shape[1:]
    return laid_out(rng, np.asarray(rng.integers(low, high, shape)).astype(dtype))
