"""Writes the *.txt files next to it: what NumPy 2.5.3 computes for the cases in the tests.

Run it with that version of NumPy. A result is recorded as a hash if it has to be the same
on every machine, and otherwise as a number.
"""

import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
MASK = 2**64 - 1
KINDS = ["divide by zero", "overflow", "underflow", "invalid value"]

LENGTH, REDUCED = 37, 300
ELEMENTWISE = """
add subtract multiply divide floor_divide remainder divmod fmod power square reciprocal
positive negative absolute fabs sign conjugate _ones_like maximum minimum fmax fmin clip
equal not_equal less less_equal greater greater_equal logical_and logical_or logical_xor
logical_not bitwise_and bitwise_or bitwise_xor invert left_shift right_shift gcd lcm
bitwise_count sqrt rint floor ceil trunc copysign nextafter spacing modf frexp ldexp
signbit isnan isinf isfinite heaviside degrees radians
""".split()
# Types whose results are only recorded as numbers.
INEXACT = {
    "power": "efdFD",
    "multiply": "FD",
    "square": "FD",
    "absolute": "FD",
    "sign": "FD",
    "sqrt": "FD",
}

UNARY = """
exp exp2 expm1 log log2 log10 log1p sqrt cbrt sin cos tan arcsin arccos arctan sinh cosh tanh
arcsinh arccosh arctanh degrees rad2deg radians deg2rad square sign
""".split()
BINARY = "power float_power arctan2 hypot logaddexp logaddexp2 multiply".split()

INDEXED = {
    "add": "bBhHiIlLqQefdFD",
    "subtract": "bBhHiIlLqQefdFD",
    "multiply": "bBhHiIlLqQefdFD",
    "divide": "efd",
    "floor_divide": "bBhHiIlLqQefd",
    "maximum": "bBhHiIlLqQefd",
    "minimum": "bBhHiIlLqQefd",
    "fmax": "bBhHiIlLqQefd",
    "fmin": "bBhHiIlLqQefd",
}

raised = set()


def fnv1a(data, state=0xCBF29CE484222325):
    for byte in data:
        state = ((state ^ byte) * 0x100000001B3) & MASK
    return state


class Random:
    """SplitMix64, started with the hash of a text."""

    def __init__(self, text):
        self.state = fnv1a(text.encode())

    def next(self):
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        return z ^ (z >> 31)

    def number(self, code, special):
        """A number of a type; some of them are special ones, if wanted."""
        r = self.next()
        if code == "?":
            return bool(r >> 8 & 1)
        if code in "FD":
            parts = Random("")
            parts.state = r
            return complex(
                parts.number(code.lower(), special), parts.number(code.lower(), special)
            )
        if code in "efd":
            info = np.finfo(code)
            numbers = [0.0, 1.0, 0.5, 2.0, 1.5, 2.5, 3.0, np.inf]
            numbers += [info.max, info.tiny, info.smallest_subnormal]
            if special and r & 3 == 0:
                choice = (r >> 2) % (2 * len(numbers) + 1)
                if choice == 2 * len(numbers):
                    return np.nan
                return numbers[choice // 2] * (-1 if choice % 2 else 1)
            return ((r >> 11) * 2.0**-53 - 0.5) * 200
        info = np.iinfo(code)
        bits = r >> 8
        if special and r & 3 == 0:
            bits = [0, 1, 2, 3, info.max, info.min, -1, -2][(r >> 2) % 8]
        bits &= 2**info.bits - 1
        return bits - 2**info.bits if bits > info.max else bits

    def small(self, code):
        """A small integer, for sums that are the same in any order."""
        r = self.next() >> 8
        if code in "FD":
            return complex(r % 9 - 4, r // 9 % 9 - 4)
        return r % 9 - 4

    def array(self, code, length, special):
        with np.errstate(all="ignore"):
            return np.array([self.number(code, special) for _ in range(length)], code)


class Digest:
    """The hash of the results of several calls, and of the floating point errors."""

    def __init__(self, unsigned_zeros=False):
        self.state = fnv1a(b"")
        self.unsigned_zeros = unsigned_zeros

    def add(self, call):
        raised.clear()
        results = call()
        flags = sum(1 << i for i, kind in enumerate(KINDS) if kind in raised)
        for result in results if isinstance(results, tuple) else (results,):
            result = np.ascontiguousarray(result).ravel()
            if result.dtype.kind in "fc":
                result = result.view(result.real.dtype).copy()
                result[np.isnan(result)] = np.nan
                if self.unsigned_zeros:
                    result[result == 0] = 0
            self.state = fnv1a(result.tobytes(), self.state)
        self.state = fnv1a([flags], self.state)

    def __str__(self):
        return f"{(self.state ^ self.state >> 32) & 0xFFFFFFFF:08x}"


def elementwise(name, types, special):
    inputs, outputs = types.split("->")
    ufunc = getattr(np._core.umath, name)
    random = Random(f"{name} {types} {int(special)}")

    def operand(k, length):
        if name == "power" and k == 1:
            return np.array([random.next() >> 8 & 7 for _ in range(length)], inputs[k])
        if name == "ldexp" and k == 1:
            return np.array([(random.next() >> 8) % 41 - 20 for _ in range(length)], inputs[k])
        return random.array(inputs[k], length, special)

    arrays = [operand(k, 3 * LENGTH) for k in range(len(inputs))]

    digest = Digest(unsigned_zeros=name in ("fmax", "fmin"))
    plain = [a[:LENGTH] for a in arrays]
    digest.add(lambda: ufunc(*plain, signature=types))
    strided = [a[: LENGTH * abs(s)][::s] for a, s in zip(arrays, (2, -1, 3))]
    # NumPy has a bug: some of its loops write booleans next to each other here.
    steps = (1,) if outputs == "?" else (2, 3)
    out = tuple(np.zeros(3 * LENGTH, c)[: LENGTH * s][::s] for c, s in zip(outputs, steps))
    digest.add(lambda: ufunc(*strided, out=out, signature=types))
    if len(inputs) > 1:
        numbers = [np.broadcast_to(a[:1], LENGTH) for a in plain[1:]]
        digest.add(lambda: ufunc(plain[0], *numbers, signature=types))
    if len(inputs) == 2:
        number = np.broadcast_to(plain[0][:1], LENGTH)
        digest.add(lambda: ufunc(number, plain[1], signature=types))
    if types == f"{outputs}{outputs}->{outputs}":
        values = operand(1, 2 * REDUCED + 1)
        for step in (1, 2):
            column = values[1:][: REDUCED * step][::step]
            digest.add(lambda: ufunc.reduce(column, initial=values[0], dtype=outputs))
    return digest


def matrices(data, count, rows, columns, layout):
    """A stack of matrices whose items are contiguous, transposed, spread or backwards."""
    row, column, start = [
        (columns, 1, 0),
        (1, rows, 0),
        (2 * columns + 1, 2, 0),
        (-columns, -1, rows * columns - 1),
    ][layout]
    size = data.itemsize
    stack = (2 * columns + 1) * rows + 1
    return np.lib.stride_tricks.as_strided(
        data[start:], (count, rows, columns), (stack * size, row * size, column * size)
    )


def products(code):
    """The digests of the generalised ufuncs, `np.dot` and `np.vdot`."""
    random = Random(f"products {code}")
    exact = code not in "fdFD"

    def stack(count, rows, columns, layout):
        length = count * ((2 * columns + 1) * rows + 1)
        if exact:
            data = random.array(code, length, True)
        else:
            data = np.array([random.small(code) for _ in range(length)], code)
        return matrices(data, count, rows, columns, layout)

    names = ["matmul", "matvec", "vecmat", "vecdot"]
    # The signs of zeros depend on how BLAS arranges the operations.
    *digests, dot, vdot = [Digest(unsigned_zeros=not exact) for _ in range(6)]
    digests = dict(zip(names, digests))
    for m, n, p in [(1, 1, 1), (3, 4, 5), (7, 3, 1), (1, 6, 4), (2, 0, 3), (9, 17, 12)]:
        for layout in range(4):
            a, b = stack(2, m, n, layout), stack(2, n, p, layout ^ 1)
            x, y = stack(2, n, 1, layout)[..., 0], stack(2, m, 1, layout)[..., 0]
            digests["matmul"].add(lambda: np.matmul(a, b))
            digests["matvec"].add(lambda: np.matvec(a, x))
            digests["vecmat"].add(lambda: np.vecmat(y, a))
            digests["vecdot"].add(lambda: np.vecdot(x, a[:, 0, :]))
            with np.errstate(all="ignore"):
                dot.add(lambda: np.dot(x[0], a[0, 0]))
                vdot.add(lambda: np.vdot(x[0], a[0, 0]))
    return [*digests.items(), ("dot", dot), ("dotc", vdot)]


def indexed(name, code, special):
    random = Random(f"at {name} {code} {int(special)}")
    array = random.array(code, 20, special)
    indices = np.array([random.next() % 40 - 20 for _ in range(100)], np.intp)
    values = random.array(code, 100, special)
    digest = Digest(unsigned_zeros=name in ("fmax", "fmin"))

    def call():
        getattr(np, name).at(array, indices, values)
        return array

    digest.add(call)
    return digest


def write(name, lines):
    (HERE / name).write_text("".join(line + "\n" for line in lines))


def main():
    np.seterr(all="call")
    np.seterrcall(lambda kind, _: raised.add(kind))
    source = (HERE / "../../ufunc/definitions.rs").read_text()
    table = {
        name: [case for case in dict.fromkeys(types.split()) if not set(case) & set("gGOMm")]
        for name, types in re.findall(r'def\("(\w+)",[^\n]*\n\s*"([^"]*)"\),', source)
    }

    lines = []
    for name in ELEMENTWISE:
        for types in table[name]:
            if types[0] not in INEXACT.get(name, ""):
                digests = [elementwise(name, types, special) for special in (False, True)]
                lines.append(f"{name} {types} {digests[0]} {digests[1]}")
    write("elementwise.txt", lines)

    lines = []
    for code in "?bBhHiIlLqQefdFD":
        lines += [f"{name} {code} {digest}" for name, digest in products(code)]
    write("products.txt", lines)

    lines = []
    for name, codes in INDEXED.items():
        for code in codes:
            digests = [indexed(name, code, special) for special in (False, True)]
            lines.append(f"{name} {code} {digests[0]} {digests[1]}")
    write("indexed.txt", lines)

    lines = []
    for name in UNARY + BINARY:
        for types in table[name]:
            inputs, output = types.split("->")
            if inputs[0] not in "efdFD":
                continue
            numbers = [1.25, 0.75] if name == "arccosh" else [0.625, 1.75]
            if inputs[0] in "FD":
                numbers = [complex(x, 0.5 - x) for x in numbers]
            arguments = [np.array([x], c) for x, c in zip(numbers, inputs)]
            result = getattr(np, name)(*arguments, signature=types)
            values = [complex(x[0]) for x in (*arguments, result)]
            numbers = " ".join(f"{x.real!r} {x.imag!r}" for x in values)
            lines.append(f"{name} {types} {numbers}")
    write("functions.txt", lines)


main()
