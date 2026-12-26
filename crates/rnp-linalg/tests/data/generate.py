"""Writes gufuncs.txt, inputs and outputs of the loops of numpy.linalg._umath_linalg.

Run it with the stock NumPy that serves as the reference. The file consists of cases:

    svd_s DDdD 3 2 2        name, types, and the core dimensions the loop receives
    > 1.0 0.0 ...           an input in C order, complex numbers as pairs
    = 1e-15 1.0 0.0 ...     what a loop that works in place turned the input into
    < 1e-15 1.0 0.0 ...     an output, preceded by the tolerance
    ! invalid over          floating point exceptions, if any

The tolerance of an output is a multiple of what happens to it when the inputs are
disturbed in the last place.
"""

import pathlib
import re

import numpy as np
from numpy.linalg import _umath_linalg as loops

DISTURBANCES = 20
FACTOR = 20
rng = np.random.default_rng(20250711)
lines = []


def number(x):
    text = repr(x.item()) if x.dtype.itemsize == 8 or x.dtype.kind == "i" else str(x)
    return text.removesuffix(".0")


def numbers(x):
    x = np.ascontiguousarray(x)
    if x.dtype.kind == "c":
        x = np.stack([x.real, x.imag], -1)
    return " ".join(number(v) for v in x.ravel())


def call(name, types, inputs):
    """Returns the inputs after the call, the outputs and the exceptions."""
    seen = set()
    inputs = [np.array(x, copy=True, order="C") for x in inputs]
    signature = types[: len(inputs)] + "->" + types[len(inputs) :]
    with np.errstate(all="call", call=lambda what, _: seen.add(what.split()[0])):
        out = getattr(loops, name)(*inputs, signature=signature)
    return inputs, out if isinstance(out, tuple) else (out,), seen


def disturbed(x):
    if x.dtype.kind == "i" or x.size == 0:
        return x
    parts = np.ascontiguousarray(x).view(x.real.dtype)
    eps = np.finfo(parts.dtype).eps
    noise = 1 + eps * rng.integers(-1, 2, parts.shape).astype(parts.dtype)
    return (parts * noise).astype(parts.dtype).view(x.dtype).reshape(x.shape)


def case(name, types, *inputs, exact=False):
    """Records a call; `exact` marks inputs whose structure must not be disturbed."""
    inputs = [np.asarray(x).astype(t) for x, t in zip(inputs, types)]
    after, outputs, seen = call(name, types, inputs)
    in_place = name == "qr_r_raw"
    results = [after[0], *outputs] if in_place else list(outputs)
    eps = np.finfo(np.dtype(types[0])).eps
    spread = [0.0] * len(results)
    if not exact:
        for _ in range(DISTURBANCES):
            after, others, _ = call(name, types, [disturbed(x) for x in inputs])
            others = [after[0], *others] if in_place else others
            for i, (x, y) in enumerate(zip(results, others)):
                with np.errstate(invalid="ignore"):
                    change = np.abs(x - y)
                spread[i] = max(spread[i], np.max(change, initial=0, where=np.isfinite(change)))

    dims = {}
    operands = re.findall(r"\(([^)]*)\)", getattr(loops, name).signature)
    for names, x in zip(operands, [*inputs, *outputs]):
        dims.update(zip(names.replace(" ", "").split(","), x.shape))
    case_lines = [" ".join([name, types, *map(str, dims.values())])]
    for x in inputs:
        case_lines.append(("> " + numbers(x)).strip())
    for i, x in enumerate(results):
        if x.dtype.kind == "i":
            tolerance = 0.0
        else:
            size = np.max(np.abs(x), initial=0, where=np.isfinite(x))
            tolerance = float(FACTOR * (spread[i] + eps * size))
            if tolerance > 1e-2 * size:
                # Such as an eigenvector whose sign depends on rounding.
                print("skipped:", name, types, [x.shape for x in inputs], tolerance / size)
                return results
        mark = "=" if in_place and i == 0 else "<"
        case_lines.append(f"{mark} {tolerance:.1e} {numbers(x)}".strip())
    if name not in ("det", "slogdet"):
        assert seen <= {"invalid"}, seen
    seen &= {"invalid", "overflow"}
    if seen:
        case_lines.append(" ".join(["!", *sorted(seen)]))
    lines.extend(case_lines)
    return results


def rand(m, n, t):
    x = rng.normal(size=(m, n))
    if t in "FD":
        x = x + 1j * rng.normal(size=(m, n))
    return np.round(x, 2)


def hilbert(n):
    i = np.arange(1, n + 1)
    return 1 / (i[:, None] + i - 1)


JORDAN = [[2, 1, 0], [0, 2, 1], [0, 0, 2]]
SINGULAR = [[1, 2, 0], [2, 4, 1], [4, 8, 3]]
NAN = [[1, 2], [np.nan, 3]]
ROTATION = [[0, -1], [1, 0]]

for t, r in ("ff", "dd", "Ff", "Dd"):
    wide = t in "dD"
    big, tiny = (1e200, 1e-200) if wide else (1e25, 1e-25)
    c = r.upper()
    i = 1j if t in "FD" else 0
    general = [rand(1, 1, t), [[1, 2], [3, 4 + i]], rand(4, 4, t)]
    if wide:
        general += [rand(6, 6, t), hilbert(5)]
    empty = np.zeros((0, 0))

    for a in [empty, *general, rand(3, 3, t) * big, rand(3, 3, t) * tiny]:
        case("det", t + t, a)
        case("slogdet", t + t + r, a)
    for a in [SINGULAR, np.zeros((2, 2)), [[0, 1], [1, 0]]]:
        case("det", t + t, a, exact=True)
        case("slogdet", t + t + r, a, exact=True)

    for a in [empty, *general, rand(3, 3, t) * tiny]:
        n = len(a)
        case("solve", 3 * t, a, rand(n, 2, t))
        case("solve1", 3 * t, a, rand(n, 1, t)[:, 0])
        case("inv", 2 * t, a)
    case("solve", 3 * t, rand(3, 3, t), np.zeros((3, 0)))
    for a in [SINGULAR, [[0, 0], [0, 0]], [[0, 1], [1, 0]]]:
        n = len(a)
        case("solve", 3 * t, a, rand(n, 2, t), exact=True)
        case("solve1", 3 * t, a, rand(n, 1, t)[:, 0], exact=True)
        case("inv", 2 * t, a, exact=True)

    # The loops may only look at one of the triangles.
    for a in [empty, [[1, -2 + i], [2 - i, 5]], rand(5, 5, t), rand(3, 3, t) * big]:
        for name in ("eigh_lo", "eigh_up"):
            case(name, t + r + t, a)
        for name in ("eigvalsh_lo", "eigvalsh_up"):
            case(name, t + r, a)
    for a in [np.zeros((2, 2)), np.eye(3), [[2, 1, 0], [1, 2, 0], [0, 0, 1]], NAN]:
        case("eigh_lo", t + r + t, a, exact=True)
        case("eigvalsh_lo", t + r, a, exact=True)
    for a in [empty, [[4]], rand(5, 5, t) + 6 * np.eye(5), [[1, 2], [2, 1]], np.zeros((2, 2))]:
        for name in ("cholesky_lo", "cholesky_up"):
            case(name, t + t, a, exact=len(a) == 2)

    if t != "F":
        for a in [empty, *general, rand(5, 5, t), rand(3, 3, t) * tiny, rand(3, 3, t) * big]:
            case("eig", t + c + c, a)
            case("eigvals", t + c, a)
        for a in [JORDAN, np.zeros((2, 2)), ROTATION, np.triu(rand(4, 4, t)), NAN]:
            # The larger part of a complex vector is made real. Here rounding decides which it is.
            if t == "d" or a is not ROTATION:
                case("eig", t + c + c, a, exact=True)
            case("eigvals", t + c, a, exact=True)

    for m, n in [(1, 1), (3, 3), (5, 3), (3, 5), (1, 4), (4, 1), (2, 0), (0, 3)]:
        a = rand(m, n, t)
        case("svd", t + r, a)
        case("svd_s", t + t + r + t, a)
        if m != n:
            # Vectors that belong to no singular value are determined by the
            # algorithm, but not well.
            case("svd_f", t + t + r + t, a, exact=min(m, n) < 2)
    for a in [np.zeros((2, 3)), np.eye(3, 2), NAN]:
        case("svd_f", t + t + r + t, a, exact=True)
    case("svd", t + r, np.outer([1, 2, 3], [1, -1, 2, 0.5]), exact=True)

    types = t + t + r + t + r + "i" + r
    cut = 1e-10 if wide else 1e-4
    # Without rows, NumPy returns whatever is in memory as the solution.
    for m, n in [(3, 3), (5, 3), (3, 5), (4, 1), (1, 4), (3, 0)]:
        case("lstsq", types, rand(m, n, t), rand(m, 2, t), cut)
    case("lstsq", types, np.outer([1, 2, 3], [1, -1]), rand(3, 1, t), cut)
    case("lstsq", types, np.diag([4, 2, 1]), rand(3, 1, t), 0.3)
    case("lstsq", types, np.zeros((3, 2)), rand(3, 1, t), cut, exact=True)

    if wide:
        for m, n in [(1, 1), (4, 4), (5, 3), (3, 5), (1, 3), (3, 1), (2, 0), (0, 2)]:
            packed, tau = case("qr_r_raw", t + t, rand(m, n, t))
            case("qr_reduced", 3 * t, packed, tau)
            if m > n:
                case("qr_complete", 3 * t, packed, tau)

path = pathlib.Path(__file__).with_name("gufuncs.txt")
path.write_text("\n".join(lines) + "\n")
print(path, path.stat().st_size, "bytes", sum(line[0].isalpha() for line in lines), "cases")
