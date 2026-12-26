"""Golden files for casts between numeric dtypes (crates/core/tests/casting/numeric.rs)."""

import itertools
import warnings

from golden import *  # noqa: F403  (must come before numpy)
import numpy as np

DTYPES = ALL_NUMERIC + LONGLONGS + LONGDOUBLES
LIMITS = [2**7, 2**8, 2**15, 2**16, 2**31, 2**32, 2**63, 2**64]


def values(dtype):
    """Values that are special for `dtype` or for one that it may be converted to."""
    if dtype.kind == "b":
        # Bytes that views can leave in a bool array.
        return np.array([0, 1, 2, 255], "u1").view("?")
    if dtype.kind in "iu":
        info = np.iinfo(dtype)
        near = [v for x in [*LIMITS, 65504, 65520, 2**24, 2**53] for v in (x - 1, x, x + 1)]
        near += [0, 1, 2, 77, 2**25 + 2, 2**26 - 2, 2**54 + 2, 2**55 - 2, info.max, info.min]
        return np.array([v for x in near for v in {x, -x} if info.min <= v <= info.max], dtype)
    if dtype.kind == "c":
        x = values(dtype.type(0).real.dtype)
        # One part at a time, so that errors tell which one matters.
        re, im = np.zeros((2, 2 * len(x)), x.dtype)
        re[: len(x)] = x
        im[len(x) :] = x
        out = np.empty(2 * len(x), dtype)
        out.real, out.imag = re, im
        return out
    near = [0.0, 0.3, 0.5, 1.0, 1.5, 100.7, 65504, 65500, 65520, 65519, 2049, 1e10, 1e19]
    near += [1e-5, 6e-8, 3e-8, 2.9e-8, 1e-40, 1e-45, 1e-50, 1e300, 3.4028235e38, 3.4028236e38, np.inf]
    for x in LIMITS:
        near += [x, x - 1, x - 0.5, x + 1, float(np.nextafter(np.float32(x), np.float32(0)))]
    with np.errstate(all="ignore"):
        x = np.array(near, "f8").astype(dtype)
        x = np.concatenate([x, -x, np.array([np.nan], dtype)])
    keep = np.unique(x.astype("f8").view("i8"), return_index=True)[1]
    return x[np.sort(keep)]


def filled(n, dtype):
    out = np.zeros(n, dtype)
    out.view("u1")[...] = GAP
    return out


def copyto(dst, src):
    np.copyto(dst, src, casting="unsafe")


def to_longdouble(src, dtype):
    """Results as a type that can be recorded; the port has no other precision."""
    return src.astype(dtype).astype("d" if dtype.char == "g" else "D")


def flags(src, dtype, lengths):
    """Floating point errors raised by converting many copies of each value."""
    out = np.zeros((len(src), len(lengths)), "u1")
    seen = 0

    def handler(_, flag):
        nonlocal seen
        seen = flag

    old = np.seterrcall(handler)
    try:
        with np.errstate(all="call"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for i in range(len(src)):
                for j, n in enumerate(lengths):
                    seen = 0
                    np.repeat(src[i : i + 1], n).astype(dtype)
                    out[i, j] = seen
    finally:
        np.seterrcall(old)
    return out


def same_value(src, dtype):
    """How each value fares: 0 converted, 1 other value, 2 imaginary part lost."""
    out = np.zeros(len(src), "u1")
    name = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(len(src)):
            try:
                src[i : i + 1].astype(dtype, casting="same_value")
            except ValueError as e:
                message = str(e)
                out[i] = 2 if message.endswith(": imag is not 0") else 1
                message = message.removesuffix(": imag is not 0")
                assert name in (None, message)
                name = message
    return out, name


def strict(src, dtype):
    return src.astype(dtype, casting="same_value")


def main():
    g = Golden("core", "casting_numeric")
    for a in DTYPES:
        x = values(a)
        for b in DTYPES:
            # Contiguous, as a whole and in all lengths around the size of vectors.
            if b.char in "gG":
                g.case("to_longdouble", to_longdouble, x, b)
            else:
                g.case("copyto", copyto, filled(len(x), b), x, mutates=0)
            g.case("flags", flags, x, b, (1, 67))
            # In the port `longdouble` is `double`.
            if b.kind != "b" and {a.char, b.char} not in ({"d", "g"}, {"D", "G"}):
                y = x
                if b.char in "gG" and a.char in "lLqQ":
                    y = np.array([v for v in x.tolist() if abs(v) <= 2**53], a)
                g.case("same_value", same_value, y, b)
    # Comparing signalling NaNs with 0 is an error, except for halves.
    for a, bits in ("e", 0x7C01), ("f", 0x7F800001), ("d", 0x7FF0000000000001):
        x = np.zeros((4, 2), f"u{np.dtype(a).itemsize}")
        x[[0, 1, 2], [0, 1, 1]] = bits
        x[2, 0] = np.ones(1, a).view(x.dtype)[0]
        for d in (a, a.upper()) if a != "e" else a:
            y = x.view(d).ravel()
            for y in y, y.byteswap().view(y.dtype.newbyteorder("S")):
                g.case("flags", flags, y, np.dtype("?"), (1, 67))
    g.save()

    g = Golden("core", "casting_layout", duplicates="skip")
    plain = [d for d in DTYPES if d.char not in "gGqQ"]
    for a in plain:
        some = values(a)
        some = some[:: max(1, len(some) // 9)]
        for b in plain:
            swapped = a.newbyteorder("S"), b.newbyteorder("S")
            for f, t in ((swapped[0], b), (a, swapped[1]), swapped):
                if (f, t) != (a, b) and not (f == a and t == b):
                    g.case("copyto", copyto, filled(len(some), t), some.astype(f), mutates=0)
            y = _strided(some)
            g.case("copyto", copyto, _strided(filled(len(some), b)), y, mutates=0)
            y = _unaligned(some)
            out = _unaligned(filled(len(some), b))
            if y is not None or out is not None:
                y = some if y is None else y
                out = filled(len(some), b) if out is None else out
                g.case("copyto", copyto, out, y, mutates=0)
            one = np.broadcast_to(some[-2:-1], (5,)).copy()
            g.case("copyto", copyto, filled(5, b), np.broadcast_to(one[:1].copy(), (5,)), mutates=0)

    # The way NumPy's compiler groups conversions to uint32 shows in the results.
    for a in "fdFD":
        for n in (*range(1, 10), 16, 17, 126, 127, 128, 129, 130, 131, 132, 133, 260):
            x = np.resize(np.array([-3e9, 3e9, 5e9, np.nan, 7]), n).astype(a)
            for y in (x, x.astype(x.dtype.newbyteorder("S")), _strided(x), _unaligned(x)):
                g.case("copyto", copyto, filled(n, np.dtype("I")), y, mutates=0)
            g.case("copyto", copyto, _unaligned(filled(n, np.dtype("I"))), x, mutates=0)
            g.case("copyto", copyto, filled(n, np.dtype(">u4")), x, mutates=0)
        # Swapped sides go through buffers. The kernel between these depends on the operands.
        for n in 3, 5, 6, 9, 130:
            x = np.resize(np.array([-3e9, 3e9, 5e9, np.nan, 7]), n).astype(a)
            for f, t in itertools.product("<>", repeat=2):
                y, out = x.astype(f + x.dtype.str[1:]), filled(n, np.dtype(t + "u4"))
                for change in _strided, _unaligned:
                    if f + t != "<<":
                        g.case("copyto", copyto, change(out), y, mutates=0)
                        g.case("copyto", copyto, out, change(y), mutates=0)
                        g.case("copyto", copyto, change(out), change(y), mutates=0)

    # Errors on the way through many elements, and several dimensions.
    x = np.arange(300.0)
    for bad in (0, 127, 128, 299):
        y = x.copy()
        y[bad] += 0.5
        for z in (y, y.astype(">f8"), _strided(y), _unaligned(y)):
            g.case("strict", strict, z, np.dtype("i4"))
    for y in (x.reshape(3, 100), x.reshape(3, 100).T, x.reshape(5, 4, 15).transpose(1, 0, 2)):
        for d in "i4", ">i4", "f4", "F":
            g.case("strict", strict, y, np.dtype(d))
    g.case("strict", strict, x[:3] + 1j, np.dtype("f4"))
    g.case("strict", strict, x[:3] + 0j, np.dtype("f4"))
    g.case("strict", strict, x[:0] + 0j, np.dtype("f4"))
    g.save()


if __name__ == "__main__":
    from golden import _strided, _unaligned

    main()
