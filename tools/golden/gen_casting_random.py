"""Golden files for casts between random dtypes, with random values, layouts and errors in
the middle of the data (crates/core/tests/casting/random.rs)."""

import random
import warnings

from golden import GAP, Golden, _reversed, _strided, _unaligned

import numpy as np

choice = random.Random(414243)
rng = np.random.default_rng(414243)
NUMBERS = "?bBhHiIlLqQefdFD"
WORDS = ["0", "1", "2", "7", "-1", "12", "3.5", "1e3", "nan", "inf", "-0", "1j", "2+3j", ""]
WORDS += ["5 ", " 6", "9", "1_2", "255", "-129", "70000", "x"]


def retry(make):
    """Not every random combination is a dtype."""

    def wrapped(*args):
        while True:
            try:
                return make(*args)
            except ValueError:
                pass

    return wrapped


def swapped(dtype):
    return dtype.newbyteorder("S") if choice.random() < 0.3 else dtype


def plain():
    k = choice.random()
    if k < 0.55:
        return swapped(np.dtype(choice.choice(NUMBERS)))
    if k < 0.7:
        return np.dtype(f"S{choice.choice([0, 1, 2, 3, 4, 5, 8, 20])}")
    if k < 0.85:
        return swapped(np.dtype(f"U{choice.choice([0, 1, 2, 3, 5, 8])}"))
    return np.dtype(f"V{choice.choice([0, 1, 2, 3, 4, 8, 16])}")


def spread(names, formats):
    """Fields in random order and with gaps."""
    at = 0
    offsets = dict.fromkeys(names)
    for i in choice.sample(range(len(names)), len(names)):
        at += choice.choice([0, 0, 1, 4])
        offsets[names[i]] = at
        at += formats[i].itemsize
    size = at + choice.choice([0, 0, 1, 4])
    return np.dtype(
        {"names": names, "formats": formats, "offsets": list(offsets.values()), "itemsize": size}
    )


@retry
def any_dtype(depth):
    k = choice.random()
    if depth == 0 or k < 0.5:
        return plain()
    if k < 0.7:
        shape = tuple(choice.choice([0, 1, 1, 2, 2, 3]) for _ in range(choice.randint(1, 3)))
        return np.dtype((any_dtype(depth - 1), shape))
    names = choice.sample("abcd", choice.choice([0, 1, 1, 2, 2, 3]))
    formats = [any_dtype(depth - 1) for _ in names]
    if k < 0.85:
        return np.dtype(list(zip(names, formats, strict=True)), align=choice.random() < 0.3)
    return spread(names, formats)


@retry
def similar(dtype, depth=3):
    if dtype.subdtype:
        base, shape = dtype.subdtype
        if choice.random() < 0.4:
            shape = tuple(choice.choice([n, n, 1, n + 1]) for n in shape)
        if choice.random() < 0.2:
            shape = choice.choice([(*shape, 1), (2, *shape)])
        base = similar(base, depth - 1)
        return base if choice.random() < 0.15 else np.dtype((base, shape))
    if dtype.names:
        if choice.random() < 0.1:
            return similar(dtype[dtype.names[0]])
        names = [choice.choice([n, n, n, n + "x"]) for n in dtype.names]
        formats = [similar(dtype[n], depth - 1) for n in dtype.names]
        if choice.random() < 0.5:
            return np.dtype(list(zip(names, formats, strict=True)))
        return spread(names, formats)
    k = choice.random()
    if k < 0.55:
        return dtype
    if k < 0.7:
        return dtype.newbyteorder("S")
    if k < 0.8 and depth:
        return np.dtype([("q", dtype)])
    return np.dtype((dtype, (1,))) if k < 0.85 else plain()


def overruns(a, b):
    """NumPy reads outside of the element for unequal subarrays without elements."""
    if a.names and b.names and len(a.names) == len(b.names):
        return any(overruns(a[x], b[y]) for x, y in zip(a.names, b.names, strict=True))
    if a.names:
        return any(overruns(a[x], b) for x in a.names)
    if b.names:
        return any(overruns(a, b[x]) for x in b.names)
    (base_a, shape_a), (base_b, shape_b) = a.subdtype or (a, ()), b.subdtype or (b, ())
    if shape_a != shape_b and 0 in shape_a + shape_b:
        return True
    return (base_a, base_b) != (a, b) and overruns(base_a, base_b)


def plain_values(dtype, n):
    if dtype.kind == "b":
        return rng.integers(0, 2, n).astype(dtype)
    if dtype.kind in "iufc":
        return (rng.integers(-200, 200, n) / choice.choice([1, 1, 4])).astype(dtype)
    words = WORDS if choice.random() < 0.3 else ["1", "2", "30"]
    if dtype.kind in "SU":
        return np.array([choice.choice(words) for _ in range(n)]).astype(dtype)
    size = dtype.itemsize
    text = b"".join(choice.choice(words).encode().ljust(size, b"\0")[:size] for _ in range(n))
    return np.frombuffer(text, dtype) if size else np.zeros(n, dtype)


def fill(view):
    if view.dtype.names is not None:
        for name in view.dtype.names:
            fill(view[name])
    elif view.size:
        view[...] = plain_values(view.dtype, view.size).reshape(view.shape)


def background(n, dtype):
    out = np.zeros(n, dtype)
    if out.itemsize:
        out.view(f"V{out.itemsize}")[...] = bytes([GAP]) * out.itemsize
    return out


def copyto(dst, src):
    np.copyto(dst, src, casting="unsafe")


def direct_info(a, b):
    from numpy._core._multiarray_umath import _get_castingimpl

    level, _, view = _get_castingimpl(type(a), type(b))._resolve_descriptors((a, b))
    rules = ["no", "equiv", "safe", "same_kind", "unsafe"]
    return None if level < 0 else (rules[level & 63], view)


def structured(g):
    done = 0
    while done < 1500:
        a = any_dtype(3)
        b = similar(a) if choice.random() < 0.8 else any_dtype(2)
        if a.kind != "V" and b.kind != "V":
            continue
        g.case("cast_info", direct_info, a, b)
        if a.subdtype or b.subdtype:
            a, b = np.dtype([("z", a)]), np.dtype([("z", b)])
        if not 0 < b.itemsize < 100 or a.itemsize > 100 or overruns(a, b):
            continue
        if not np.can_cast(a, b, "unsafe"):
            continue
        # More than one block of 128 elements is rare because it is large.
        n = 130 if a.itemsize + b.itemsize < 12 and choice.random() < 0.3 else choice.choice([1, 3, 5])
        src = background(n, a)
        fill(src)
        g.case("copyto", copyto, background(n, b), src[:: choice.choice([1, 1, -1])], mutates=0)
        done += 1


@np.errstate(all="ignore")
def wild(dtype, n):
    """Numbers of all magnitudes, many of them near the limits of other types."""
    if dtype.kind == "b":
        return rng.integers(0, 2, n).astype(dtype)
    if dtype.kind in "iu":
        x = rng.integers(0, 2**64, n, "u8") >> rng.integers(0, 64, n, "u8")
        return np.where(rng.random(n) < 0.5, x, ~x).astype(dtype)
    if dtype.kind == "c":
        part = np.dtype(dtype.char.lower())
        return wild(part, n) + 1j * np.nan_to_num(wild(part, n), posinf=0, neginf=0).astype(part)
    near = 2.0 ** rng.choice([7, 8, 15, 16, 31, 32, 63, 64, 128, -14, -24, -126, -149], n)
    near = near * (1 + rng.integers(-4, 5, n) * rng.choice([2.0**-52, 2.0**-23, 2.0**-10], n))
    x = np.where(rng.random(n) < 0.4, near, 2.0 ** rng.uniform(-160, 130, n))
    x = np.where(rng.random(n) < 0.06, rng.choice([np.nan, np.inf, -np.inf, 0], n), x)
    return (x * rng.choice([-1, 1], n)).astype(dtype)


def layout(x):
    k = choice.random()
    if k < 0.5:
        return x
    if k < 0.7:
        return _strided(x)
    if k < 0.85:
        return _reversed(x)
    y = _unaligned(x)
    return x if y is None else y


def same_value(src, dtype):
    return src.astype(dtype, casting="same_value")


def numbers(g):
    for a in map(np.dtype, NUMBERS):
        for b in map(np.dtype, NUMBERS):
            n = choice.choice([1, 3, 4, 5, 8, 9, 17, 33])
            x = wild(a, n).astype(swapped(a))
            g.case("copyto", copyto, _strided(background(n, swapped(b))), layout(x), mutates=0)
            # The same as fields, which are converted by other loops.
            x = wild(a, n).astype([("p", swapped(a))])
            g.case("copyto", copyto, background(n, np.dtype([("q", swapped(b))])), x, mutates=0)
            with np.errstate(all="ignore"), warnings.catch_warnings(action="ignore"):
                x = rng.integers(0, 100, n).astype(b).astype(swapped(a))
            if choice.random() < 0.5:
                x[choice.randrange(n)] = wild(a, 1)[0]
            g.case("same_value", same_value, layout(x), swapped(b))
    # Long doubles become halves by way of float, which rounds twice.
    x = np.array([65519.99999999999, 65519.9, 1 + 2.0**-11 + 2.0**-50, 1 + 3 * 2.0**-11 - 2.0**-50])
    for t in "dgDG":
        g.case("astype", astype, x.astype(t), np.dtype("e"))


def number_text():
    def digits():
        return "".join(choice.choices("0123456789", k=choice.choice([1, 2, 3, 9, 17, 20, 40])))

    def real():
        text = choice.choice(["", "", "-", "+"]) + digits()
        if choice.random() < 0.6:
            text += "." + choice.choice(["", digits()])
        if choice.random() < 0.6:
            exponents = [0, 5, 20, 37, 38, 39, 45, 46, 300, 307, 308, 309, 320, 324, 325, 330, 400]
            text += choice.choice("eE") + choice.choice(["", "-", "+"]) + str(choice.choice(exponents))
        return text

    k = choice.random()
    text = digits() if k < 0.2 else real()
    if k > 0.7:
        text += choice.choice(["+", "-"]) + real().lstrip("+-") + "j"
        if k > 0.9:
            text = f"({text})"
    if choice.random() < 0.15:
        i = choice.randrange(len(text))
        text = text[:i] + choice.choice("_. eE+-j\t\u0663\xe9\u20ac") + text[i:]
    return text


def astype(src, dtype):
    return src.astype(dtype)


def raising(src, dtype):
    with np.errstate(all="raise"):
        return src.astype(dtype)


def text(g):
    for _ in range(700):
        x = np.array([number_text()])
        for t in choice.sample(NUMBERS, 2) + [choice.choice("efdFD")]:
            g.case("astype", astype, x, np.dtype(t))
        g.case("raising", raising, x, np.dtype(choice.choice("efdFD")))
    # Python reports an overflow only while it computes the first approximation, and an
    # underflow only when that is lost.
    for word in ["1e330", "1e400", "9e323", "2e324", "8e-327", "1e-320", "1e-324", "1e-400"]:
        for real, both in [(word, f"{word}+{word}j"), (f"-{word}", f"1-{word}j")]:
            for t in "efd":
                g.case("raising", raising, np.array([real.encode()]), np.dtype(t))
                g.case("astype", astype, np.array([real]), np.dtype(t))
            for t in "FD":
                g.case("raising", raising, np.array([both]), np.dtype(t))
                g.case("astype", astype, np.array([both]), np.dtype(t))
    g.case("astype", astype, np.array(["1e39-1e40j", "1e39"]), np.dtype("F"))
    # Numbers that are no characters.
    for points in [[0x110000], [0x110000, 0x31], [0x31, 0x110000], [0xD800], [0x31, 0xD800]]:
        x = np.array(points, "u4").view(f"U{len(points)}")
        for t in ["S4", ">U2", "i4", "f8", "D"]:
            g.case("astype", astype, x, np.dtype(t))


def interrupted(g):
    """What is left in the target when an element cannot be converted."""
    words = np.array(["12"] * 130 + ["x"] + ["34"] * 5)
    targets = ["i4", ">i4", "f8", ">f8", "S2", "c8", [("a", "i4")], [("a", "i4", (1,))]]
    for source in ["S2", "U2", ">U2", "V2"]:
        x = words.astype("S2").view("V2") if source == "V2" else words.astype(source)
        for t in map(np.dtype, targets):
            if source != "S2" or t.kind != "S":
                out = background(len(x), t)
                g.case("copyto", copyto, out, x, mutates=0)
                if t.names is None and (y := _unaligned(out)) is not None:
                    g.case("copyto", copyto, y, x, mutates=0)
    x = np.array(["12"] * 130 + ["\xe9"] + ["34"] * 5)
    for source in ["U2", ">U2"]:
        for t in ["S2", "S4", "S3"]:
            g.case("copyto", copyto, background(len(x), np.dtype(t)), x.astype(source), mutates=0)


g = Golden("core", "casting_random", duplicates="skip")
structured(g)
numbers(g)
text(g)
interrupted(g)
g.save()
