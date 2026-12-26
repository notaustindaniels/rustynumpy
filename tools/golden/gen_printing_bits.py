"""Printing of numbers with random bits, wide structures and extreme options (crates/core/tests/printing.rs)."""

import golden
import numpy as np
import printing_calls as calls

g = golden.Golden("core", "printing_bits", duplicates="skip")
rng = g.rng

LEGACY = ["1.13", "1.21", "1.25", "2.1", "2.2", False]
INTS = ["b", "B", "h", "H", "i", "I", "l", "L", "q", "Q"]
FLOATS = ["e", "f", "d", "F", "D"]
TIMES = [f"{k}8[{u}]" for k in "mM" for u in ["Y", "7M", "W", "D", "2D", "h", "12h", "m", "s", "25s", "ms",
                                              "us", "10us", "ns", "100ns", "ps", "fs", "as"]]  # fmt: skip
TIMES += ["m8", "m8[7W]"]
VSTRINGS = [np.dtypes.StringDType(), np.dtypes.StringDType(na_object=None),
            np.dtypes.StringDType(na_object=np.nan), np.dtypes.StringDType(na_object="it's\n")]  # fmt: skip
TEXT = [chr(c) for c in range(0x20, 0x7F)] + list("'\"\\\n\t\r\x00\x07\x7f\x85\xa0\xad\xe9\u0300\u200b\u2028\u3000\u4e2d"
                                                 "\ue000\uffff\U0001f600\U000e0001")  # fmt: skip


def pick(items):
    return items[rng.integers(len(items))]


def chance(p):
    return bool(rng.random() < p)


def text(n):
    return "".join(pick(TEXT) for _ in range(rng.integers(0, n + 1)))


def scalar_dtype():
    kind = rng.integers(8)
    if kind < 3:
        d = np.dtype(pick(FLOATS))
    elif kind < 4:
        d = np.dtype(pick(INTS + ["?"]))
    elif kind < 5:
        d = np.dtype(pick(TIMES))
    elif kind < 6:
        d = np.dtype(f"{pick('SU')}{rng.integers(1, 12)}")
    elif kind < 7:
        d = np.dtype(f"V{rng.integers(1, 9)}")
    else:
        d = np.dtype(pick(["O", "e", "?", "M8[D]"]))
    # NumPy misreads swapped times without unit when it looks for the longest one.
    return d.newbyteorder() if chance(0.3) and d != "m8" else d


def struct_dtype(depth=0):
    names, formats, titles, offsets, end = [], [], [], [], 0
    for i in range(rng.integers(0 if depth else 1, 5)):
        base = struct_dtype(depth + 1) if depth < 2 and chance(0.2) else scalar_dtype()
        shape = tuple(int(n) for n in rng.integers(0, 6, rng.integers(1, 4))) if chance(0.3) else ()
        names.append(pick(["a", "it's", "é", "two words", "x_"]) + str(i))
        titles.append(f"title {i}" if chance(0.1) else None)
        formats.append(np.dtype((base, shape)) if shape else base)
        end += 0 if chance(0.6) else 8
        end = -(-end // 8) * 8 if base.hasobject else end
        offsets.append(end)
        end += formats[-1].itemsize
    if chance(0.5):
        return np.dtype(list(zip(names, formats)))
    d = dict(names=names, formats=formats, offsets=offsets, itemsize=end + 8 * int(rng.integers(0, 2)))
    if any(titles):
        d["titles"] = titles
    return np.dtype(d)


def objects(n, depth):
    def make(depth):
        k = rng.integers(10 if depth < 2 else 7)
        if k < 7:
            return [None, bool(chance(0.5)), int(rng.integers(-9, 9)) ** int(rng.integers(0, 40)), text(6),
                    text(5).encode(), float(floats("d", 1)[0]), complex(floats("D", 1)[0])][k]  # fmt: skip
        items = [make(depth + 1) for _ in range(rng.integers(0, 4))]
        return tuple(items) if k == 7 else items

    return golden._objects([make(depth) for _ in range(n)])


def floats(d, n):
    """Random bits, random bits of the mantissa, few bits, decimal numbers, and near powers of ten."""
    d = np.dtype(d)
    if d.kind == "c":
        out = np.empty(n, d.newbyteorder("="))
        part = np.dtype(f"f{d.itemsize // 2}")
        out.real, out.imag = floats(part, n), floats(part, n)
        return out
    u = np.dtype(f"u{d.itemsize}")
    kind = rng.integers(7)
    bits = np.frombuffer(rng.bytes(n * d.itemsize), u).copy()
    if kind == 1:
        bits &= bits.dtype.type(sum(1 << i for i in range(0, 8 * d.itemsize, 3)))
    out = bits.view(d.newbyteorder("=")).copy()
    top = min(np.finfo(out.dtype).maxexp * 0.301, 300)
    if kind == 2:
        out[:] = np.nextafter(10.0 ** rng.integers(-top, top, n), rng.choice([-np.inf, 0, np.inf], n)).astype(out.dtype)
    elif kind == 3:
        near = np.array([1e-4, 1e-3, 1e3, 1e6, 1e8, 1e16, 1.0], out.dtype)
        out[:] = np.nextafter(rng.choice(near, n), rng.choice(np.array([-np.inf, 0, 1, np.inf], out.dtype), n))
        if chance(0.5):
            out[:] = rng.choice(near, n)
    elif kind == 4:
        out[:] = rng.integers(-1000, 1000, n) / 10.0 ** rng.integers(0, 5)
    elif kind == 5:
        out[:] = rng.integers(-9, 9, n) * 0.5 ** int(rng.integers(0, 10))
    elif kind == 6:
        out[:] = 9.99999999999 * 10.0 ** rng.integers(-3, 5, n)
    if chance(0.2):
        out[rng.random(n) < 0.3] = pick([np.nan, -np.nan, np.inf, -np.inf, -0.0])
    return out


def values(d, n, in_subarray=False):
    d = np.dtype(d)
    if isinstance(d, np.dtypes.StringDType):
        a = np.array([text(20) for _ in range(n)] or [], d)
        if hasattr(d, "na_object"):
            for i in range(n):
                if chance(0.3):
                    a[i] = d.na_object
        return a
    if d.names is not None:
        a = np.zeros(n, d)
        for name in d.names:
            t = a[name]
            t[...] = values(d.fields[name][0].base, t.size, d[name].shape != ()).reshape(t.shape)
        return a
    if d.kind in "fc":
        return floats(d, n).astype(d)
    if d.kind == "O":
        # NumPy takes the sequences in subarrays for more axes.
        return objects(n, 2 if in_subarray else 0)
    if d.kind == "U":
        return np.array([text(d.itemsize // 4) for _ in range(n)], d)
    if d.kind == "b":
        return rng.integers(0, 2, n).astype(d)
    bits = np.frombuffer(rng.bytes(n * d.itemsize), d.newbyteorder("=")).copy()
    if d.kind in "iumM":
        # As many digits as possible, or few.
        v = bits.view(f"i{d.itemsize}")
        v >>= rng.integers(0, 8 * d.itemsize) if chance(0.7) else rng.integers(0, 8 * d.itemsize, n).astype(v.dtype)
        if d.kind in "mM" and chance(0.2):
            v[rng.random(n) < 0.4] = np.iinfo("i8").min
    return bits.astype(d)


def shape():
    ndim = int(pick([0, 0, 1, 1, 1, 2, 2, 3, 4, 5]))
    return tuple(int(n) for n in rng.integers(1 if chance(0.95) else 0, [1, 14, 7, 5, 4, 3][ndim] + 1, ndim))


def laid_out(a):
    if a.ndim and chance(0.3):
        a = np.array(a[(slice(None, None, -1),)], order="F", copy=True)[(slice(None, None, -1),)]
    elif a.ndim > 1 and chance(0.2):
        a = a.T
    elif a.ndim == 1 and a.size and chance(0.2):
        a = np.broadcast_to(a[:1], (int(rng.integers(1, 9)), int(rng.integers(1, 9))))
    return a


def options(p, scope):
    common = {
        "precision": lambda: pick([None, 0, 1, 2, 3, 4, 6, 9, 15, 17, 40, 200, -1]),
        "threshold": lambda: pick([-1, 0, 0.5, 1, 3, 7.5, 1000, 2**63 - 1, np.inf]),
        "edgeitems": lambda: pick([-(2**63), -7, -2, -1, 0, 1, 2, 3, 2**62]),
        "sign": lambda: pick(["-", "+", " "]),
        "floatmode": lambda: pick(["fixed", "unique", "maxprec", "maxprec_equal"]),
        "legacy": lambda: pick(LEGACY),
        "formatter": lambda: {
            str(k): pick(["angle", "repr", "lines", "wide", "empty", "return", "dots"])
            for k in rng.choice(["all", "bool", "int", "int_kind", "float", "float_kind", "complexfloat", "void",
                                 "complex_kind", "numpystr", "str_kind", "object", "datetime", "timedelta"],
                                rng.integers(1, 4))
        } if chance(0.4) else None,
    }  # fmt: skip
    own = {
        "linewidth": lambda: pick([-3, 0, 1, 10, 25, 50, 75, 200]),
        "suppress": lambda: chance(0.7),
        "nanstr": lambda: pick(["", "NAN", "?\n", "非数  ", "x" * 12]),
        "infstr": lambda: pick(["", "INF", "\u221e", "infinite\n", " "]),
    } if scope else {
        "max_line_width": lambda: pick([-3, 0, 1, 10, 25, 50, 75, 200]),
        "suppress_small": lambda: chance(0.7),
        "separator": lambda: pick(["", ",", ", ", "\n", "\t|\t", " \u3000", "::::::::::"]),
        "prefix": lambda: pick(["", "p\nq", "数(", "a longer prefix, "]),
        "suffix": lambda: pick(["", ")", "数数数", "," * 30]),
    }  # fmt: skip
    return {k: make() for k, make in (common | own).items() if chance(p)}


SPECS = ["", "8", "<30", "^+40", "*>12", "08", "+", " ", "#", ",", "_", "d", "x", "#X", "b", "o", "c", "e", ".0e", "E",
         "f", ".3F", "010.2f", "+,.2f", "g", ".17g", "#.3g", "n", "%", ".1%", "s", ".3s", "z.1f", "i", ".2", "=+20",
         "20.5"]  # fmt: skip


def directed():
    """Items without a dtype, missing strings and the smallest number of `edgeitems`."""
    structured = np.array((1.5, None), [("f", "f4"), ("o", "O")])
    plain = np.array((1.5, [4]), [("f", "f4"), ("s", "O", (1,))])
    nested = np.array((1.5, ("a",)), [("f", "f4"), ("n", [("p", "O")])])
    items = [golden._objects([v]).reshape(()) for v in (None, "x", 2.5, [1], (1, 2))]
    items += [structured, plain, nested, np.array(1.5), np.array("x")]
    items += [np.array("x", d) for d in VSTRINGS] + [np.array(d.na_object, d) for d in VSTRINGS[1:]]
    for a in items:
        for threshold in 0, 0.5, 1, -1:
            g.case("array2string", calls.array2string, a, threshold=threshold)
            g.case("array_repr", calls.array_repr, a, scope={"threshold": threshold})
        for legacy in "1.13", "2.2":
            g.case("array_repr", calls.array_repr, a, scope={"threshold": 0, "legacy": legacy})
        g.case("array_str", calls.array_str, a, scope={"threshold": 0})
        g.case("array2string", calls.array2string, a, threshold=0, formatter={"all": "angle"})
    for d in VSTRINGS[1:]:
        a = np.array(["x", d.na_object, ""], d)
        for name in "angle", "repr", "lines":
            for key in "all", "str_kind", "numpystr", "object":
                g.case("array2string", calls.array2string, a, formatter={key: name})
    g.case("format_array", calls.format_array, items[-1], ">8")
    wide = np.array([(range(5), 1.0)] * 5, [("a", "i4", (5,)), ("b", "f8")])
    for edge in -(2**63), 2**63 - 1, -(2**62), 0:
        for a in np.arange(9), np.arange(9.0), np.arange(12).reshape(3, 4), wide:
            g.case("array2string", calls.array2string, a, threshold=2, edgeitems=edge)


def main(n):
    for i in range(n):
        kind = rng.integers(10)
        d = struct_dtype() if kind < 2 else pick(VSTRINGS) if kind < 3 else scalar_dtype()
        s = shape()
        if d.itemsize * np.prod(s) > 20000:
            continue
        a = laid_out(values(d, int(np.prod(s, dtype=int))).reshape(s))
        scope = options(pick([0, 0.1, 0.4]), True)
        kw = {"scope": scope} if scope else {}
        if d.names is not None and not d.hasobject and chance(0.2):
            kw["record"] = True
        op = i % 4
        if op == 0:
            g.case("array2string", calls.array2string, a, **options(pick([0.1, 0.3, 0.6]), False), **kw)
        elif op == 1:
            g.case("array_repr", calls.array_repr, a, **kw)
        elif op == 2:
            g.case("array_str", calls.array_str, a, **kw)
        elif a.size and a.dtype.char not in "TO":
            a = a.reshape(-1)[:3].copy()
            if a.dtype.hasobject or chance(0.5):
                g.case("scalars", calls.scalars, a, **kw)
            else:
                g.case("format_all", calls.format_all, a, pick(SPECS), **kw)
    for i in range(n // 8):
        a = floats(pick("efd"), 3)
        opts = {
            "precision": lambda: pick([0, 1, 2, 5, 9, 17, 30, 60]), "min_digits": lambda: pick([0, 1, 3, 8, 25]),
            "pad_left": lambda: int(rng.integers(0, 20)), "sign": lambda: chance(0.7), "trim": lambda: pick("k.0-"),
        }  # fmt: skip
        if i % 2:
            opts |= {"fractional": lambda: chance(0.3), "pad_right": lambda: int(rng.integers(0, 20))}
        else:
            opts["exp_digits"] = lambda: int(rng.integers(0, 6))
        opts = {k: make() for k, make in opts.items() if chance(0.4)}
        if "precision" in opts and chance(0.4):
            opts["unique"] = False
        name = "positional" if i % 2 else "scientific"
        g.case(name, getattr(calls, name), a, **opts)
    g.save()


if __name__ == "__main__":
    with np.errstate(all="ignore"):
        directed()
        main(800)
