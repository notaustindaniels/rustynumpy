"""Random dtypes from other distributions than `gen_dtype.py`: long chains of operations, unions,
extreme offsets, unusual names, and pairs of dtypes that differ in one detail.

The specs are those of `gen_dtype.py`, but nothing here shares its code. `--scale N` makes N times
as many records, for a longer run by hand.
"""

import itertools
import json
import random
import re
import sys
import warnings

import golden
import numpy as np
import numpy.lib.recfunctions as rfn
from numpy._core import _internal

SCALE = 1
if "--scale" in sys.argv:
    i = sys.argv.index("--scale")
    SCALE = int(sys.argv[i + 1])
    del sys.argv[i:i + 2]
rng = random.Random(9771 + SCALE)

INT_MAX = 2**31 - 1
warnings.simplefilter("ignore")
LETTERS = list("?bBhHiIlLqQefdFDO")
TEXTS = LETTERS + [">h", ">I", ">d", ">F", "<q", "=e", "|b", "S7", "S", "U1", ">U5", "V1", "V", "V16",
                   "M8[ns]", ">m8[7D]", "m8", ">M8", "M8[4W]", "c", "str", "float", "object",
                   "timedelta64[2h]", "longlong", ">ulonglong"]
ODD_NAMES = ["", " ", "a", "A", "f0", "f1", "f10", "\\", "'", '"', "'\"", "\x00", "\x7f", "\x85", "\n", "ß",
             "\u0301", "\u200e", "\U0001f600", "\U000e0001", "名", "{", "None", ":", "a,b", "\ufeff"]
PLAIN_NAMES = [f"n{i}" for i in range(12)]


class Different(Exception):
    """A dtype that is not the same in rustynumpy on purpose."""


def parts(d):
    yield d
    if d.subdtype:
        yield from parts(d.base)
    for name in d.names or ():
        yield from parts(d.fields[name][0])


def strings_in(d):
    return any(p.num == 2056 for p in parts(d))


def check(d):
    for p in parts(d):
        if p.num in (13, 16):
            raise Different("long double")
        if p.subdtype and p.itemsize != p.base.itemsize * int(np.prod(p.shape, dtype=object)):
            raise Different("size of a subarray")
        if p.subdtype and p.names is not None:
            raise Different("fields on top of a subarray")
        if p.names is not None and p.num in (18, 19) and any(q.hasobject for q in parts(p)):
            raise Different("objects in strings")
        if p.num == 19 and p.itemsize % 4:
            raise Different("not a string")
        if p.num == 20 and p.names is None and p.subdtype is None and p.hasobject:
            raise Different("objects without a field")
        if p.itemsize < 0 or any(p.fields[n][1] + p.fields[n][0].itemsize > p.itemsize
                                 or p.fields[n][1] < 0 for n in p.names or ()):
            raise Different("sizes beyond a C int, which wrap around in NumPy")
    return d


def convert(spec, align):
    if isinstance(spec, str):
        return spec
    kind, *args = spec
    if kind == "list":
        return [((n if t is None else (t, n)), convert(f, align)) + (() if s is None else (tuple(s),))
                for n, t, f, s in args[0]]
    if kind == "dict":
        align = align or args[0].get("aligned", False)
        return args[0] | {"formats": [convert(f, align) for f in args[0]["formats"]]}
    if kind == "fields":
        if len({f[0] for f in args[0]}) < len(args[0]):
            raise Different("no dict")
        return {n: (convert(f, align), o) + (() if t is None else (t,)) for n, f, o, t in args[0]}
    if kind == "tuple":
        base, item = args
        if isinstance(item, list) and all(isinstance(n, int) for n in item):
            return (convert(base, align), tuple(item))
        return (convert(base, align), item if isinstance(item, int) else convert(item, False))
    # Python needs this one now, while its errors and warnings belong to a later moment.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            d = make(spec, align)
        except Exception as e:
            raise Different("order of errors") from e
    if caught:
        raise Different("order of warnings")
    return d


def make(spec, align=False):
    if isinstance(spec, str) or spec[0] != "of":
        return check(np.dtype(convert(spec, align), align=align))
    _, base, op, arg = spec
    d = make(base, align)
    if op == "select":
        d = d[arg]
    elif op == "names":
        if strings_in(d):
            raise Different("not copied by newbyteorder")
        d = d.newbyteorder("|")  # a copy, because the names change in place
        d.names = arg
        if {d.fields[n][2] for n in d.names if len(d.fields[n]) > 2} & set(arg):
            raise Different("NumPy confuses the field with another one that has this title")
    elif op == "order":
        d = d.newbyteorder(arg)
    elif op == "canonical":
        for p in parts(d):
            if p.subdtype and p.base.names is not None:
                new = np.result_type(p.base)
                if (new.itemsize, new.hasobject) != (p.base.itemsize, p.base.hasobject):
                    raise Different("canonical subarray")
        d = np.result_type(d)
    elif op == "times":
        d = d * arg
    elif op == "record":
        if d.subdtype and d.isalignedstruct:
            raise Different("aligned, but without fields")
        d = np.dtype((np.record, d))
    elif op == "repack":
        d = rfn.repack_fields(d, *arg)
    return check(d)


def attempt(f):
    try:
        return f()
    except Different:
        raise
    except Exception as e:
        text = e.args[0] if isinstance(e, KeyError) else str(e)
        return {"error": [type(e).__name__, text]}


def describe(d):
    r = {"repr": repr(d), "str": str(d), "name": d.name, "typestr": d.str, "order": d.byteorder,
         "descr": attempt(lambda: str(d.descr)), "size": d.itemsize, "alignment": d.alignment,
         "num": d.num, "char": d.char, "len": len(d),
         "attrs": [d.hasobject, d.isnative, d.isalignedstruct],
         "type": f"{d.type.__module__}.{d.type.__name__}"}
    if d.names is not None:
        r["offsets"] = [d.fields[n][1] for n in d.names]
        r["keys"] = sorted(k for k in d.fields if isinstance(k, str))
    return r


def record(spec, align=False):
    r = {"spec": spec} | ({"align": True} if align else {})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            d = attempt(lambda: make(spec, align))
        except Different:
            return None, None
    if caught:
        r["warnings"] = [[w.category.__name__, str(w.message)] for w in caught]
    if isinstance(d, dict):
        return r | d, None
    return r | describe(d), d


# --- random specs ----------------------------------------------------------------------------------

def shape():
    return [rng.choice([1, 1, 2, 3, 4, 0, 17]) for _ in range(rng.choice([1, 1, 1, 2, 4]))]


def comma_text():
    def item():
        repeat = rng.choice(["", "", "", "2", "(3,)", "(1,2)", " 4 ", "(2)", "()", "( 2, 2 )", "0"])
        order = rng.choice(["", "", "", "<", ">", "=", "|"])
        both = order + repeat if rng.random() < 0.5 else repeat + order
        return both + rng.choice(LETTERS + ["i4", "f8", "S3", "U2", "M8[s]", "V2", "c16", "bool", "T"])

    sep = [",", ", ", " ,", ",\t", "\n,", " , "]
    text = "".join(item() + rng.choice(sep) for _ in range(rng.randint(1, 4)))
    return text + item() if rng.random() < 0.7 else text


def format_(depth):
    p = rng.random() if depth > -2 else 1
    if depth > 0 and p < 0.35:
        return struct(depth - 1)
    if p < 0.45:
        return ["tuple", format_(depth - 1), shape()]
    if p < 0.5:
        return union(depth - 1)
    if p < 0.56:
        return comma_text()
    if p < 0.62:
        return ["of", format_(depth - 1), "order", rng.choice(["S", "<", ">", "=", "|", "L", "n"])]
    return rng.choice(TEXTS)


def names(n):
    if rng.random() < 0.25:
        return [rng.choice(ODD_NAMES) for _ in range(n)]
    return rng.sample(PLAIN_NAMES, n)


def titles(n, taken):
    if rng.random() < 0.7:
        return [None] * n
    pool = [None, None, "Title", "t'", "f1", 3, -1, "", *taken[:1], *ODD_NAMES[-4:], *(f"T{i}" for i in range(9))]
    return [rng.choice(pool) for _ in range(n)]


def size(spec, align):
    try:
        d = make(spec, align)
        return d.itemsize, d.alignment
    except Exception:
        return 8, 8


def struct(depth, align=False):
    n = rng.choice([0, 1, 1, 2, 2, 2, 3, 3, 4])
    ns = names(n)
    ts = titles(n, ns)
    fs = [format_(depth) for _ in range(n)]
    p = rng.random()
    if p < 0.4:
        return ["list", [[a, t, f, shape() if rng.random() < 0.2 else None] for a, t, f in zip(ns, ts, fs)]]
    offsets, end = [], 0
    style = rng.choice(["packed", "gaps", "random", "far", "union", "shuffled"])
    for f in fs:
        itemsize, alignment = size(f, align)
        a = alignment if align or rng.random() < 0.5 else 1
        at = {"packed": end, "gaps": end + rng.randint(0, 9), "random": rng.randint(0, 24), "union": 0,
              "far": rng.choice([end, 10**8, 10**6]), "shuffled": end}[style]
        offsets.append(-(-at // a) * a)
        end = max(end, offsets[-1] + itemsize)
    if style == "shuffled":
        order = rng.sample(range(n), n)
        ns, fs, ts, offsets = ([x[i] for i in order] for x in (ns, fs, ts, offsets))
    if p < 0.5 and end <= INT_MAX:
        return ["fields", [list(x) for x in {a: (a, f, o, t) for a, f, o, t in zip(ns, fs, offsets, ts)}.values()]]
    d = {"names": ns, "formats": fs}
    if rng.random() < 0.85:
        d["offsets"] = offsets
    if any(t is not None for t in ts):
        d["titles"] = ts
    if rng.random() < 0.4:
        d["itemsize"] = min(-(-end // 8) * 8, INT_MAX) + rng.choice([0, 0, 8, 16, 1, -8])
    if rng.random() < 0.15:
        d["aligned"] = rng.random() < 0.7
    return ["dict", d]


def union(depth):
    spec = struct(depth)
    itemsize, _ = size(spec, False)
    base = rng.choice(["V", f"V{itemsize}", "S", f"S{itemsize}", "U", "O", "i8", ">f8", "i4", "M8[s]", "c",
                       ["of", "i4", "order", "<"], ["of", spec, "record", None]])
    item = spec if rng.random() < 0.8 else rng.choice(["c", "S8", "V4", "f8", "O", ">i4", "T", "nonsense"])
    if item == "O" and base != "O":
        item = "V8"  # NumPy makes a void with references that belong to no field
    if base in ("S", "S0", "U"):
        # Strings with objects inside and pieces of characters are errors in rustynumpy, which
        # may hide other errors.
        try:
            d = make(item)
            if any(q.hasobject for q in parts(d)) and d.names is not None or d.itemsize % 4:
                base = "V"
        except Exception:
            pass
    return ["tuple", base, item]


def chain(spec, align):
    """Up to four operations, one after the other."""
    for _ in range(rng.randint(1, 4)):
        try:
            d = make(spec, align)
        except Exception:
            return spec
        op = rng.choice(["select", "select", "names", "order", "order", "canonical", "times", "record", "repack"])
        own = list(d.names or ["a"])
        keys = [k for k in d.fields or {} if isinstance(k, str)]
        lost = [f[2] for f in (d.fields or {}).values() if len(f) > 2 and isinstance(f[2], str)]
        if op == "names" and any(k not in own for k in keys):
            op = "order"
        arg = {
            "select": rng.sample(own, rng.randint(0, len(own))) + (rng.choice([keys, lost, ["zz"]])[:1]
                                                                if rng.random() < 0.15 else []),
            "names": rng.sample(PLAIN_NAMES + lost + own, len(own)) if own else [],
            "order": rng.choice([*"S<>=|", "S", "little", "big", "native", "ignore", "", "?"]),
            "times": rng.choice([1, 2, 5, 0]),
            "repack": [rng.random() < 0.5, rng.random() < 0.5],
        }.get(op)
        spec = ["of", spec, op, arg]
    return spec


def small_change(spec):
    """The spec with one detail replaced, which `==` may or may not see."""
    spec = json.loads(json.dumps(spec))
    places = []

    def walk(s):
        if isinstance(s, list) and s and s[0] in ("list", "fields"):
            for f in s[1]:
                places.append(lambda f=f: f.__setitem__(0, rng.choice(PLAIN_NAMES)))
                i = 1 if s[0] == "list" else 3
                places.append(lambda f=f, i=i: f.__setitem__(i, rng.choice([None, f[0], "T1", 3])))
                i = 2 if s[0] == "list" else 1
                places.append(lambda f=f, i=i: f.__setitem__(i, rng.choice(TEXTS)))
                walk(f[i])
        elif isinstance(s, list) and s and s[0] == "dict":
            for key, new in [("offsets", lambda x: x + rng.choice([1, 8])), ("names", lambda _: "zz"),
                             ("titles", lambda _: rng.choice([None, "T1"]))]:
                for i in range(len(s[1].get(key, ()))):
                    places.append(lambda v=s[1][key], i=i, new=new: v.__setitem__(i, new(v[i])))
            if "itemsize" in s[1]:
                places.append(lambda: s[1].__setitem__("itemsize", s[1]["itemsize"] + 8))
            for f in s[1]["formats"]:
                walk(f)
        elif isinstance(s, list) and s and s[0] in ("tuple", "of"):
            walk(s[1])

    walk(spec)
    if not places:
        return ["of", spec, "order", rng.choice("S=<>")]
    rng.choice(places)()
    return spec


def records():
    for _ in range(900 * SCALE):
        align = rng.random() < 0.3
        spec = rng.choice([struct, struct, union, format_])(rng.choice([1, 1, 2, 3]))
        r, d = record(spec, align)
        if r is not None:
            yield r
        if d is None:
            continue
        r, last = record(chain(spec, align), align)
        if r is not None:
            yield r
        other = rng.choice([small_change(spec), chain(spec, align)])
        r, e = record(other, rng.random() < 0.3)
        if e is not None and not strings_in(d) and not strings_in(e):
            r["than"] = [spec, align]
            r["equal"] = d == e
            yield r


# --- text and buffer formats ------------------------------------------------------------------------

SEEDS = ["i4", ">f8", "(2,3)f4", "3S5, U2", "M8[25ms]", "timedelta64[s/3]", "datetime64[D]", "=u2,|b1", "float32",
         "2i,3f,()d", "object", "c16", "(1,)V3,", "bytes0", "V8", "<U7", "q", "T", "m8[2W/7]", "( 1 , 2 )>i8 , ?"]
MARKS = [*"<>=|()[],.0123456789 \tacdefhilmnsuzABDGLMOQSTUVZ+-/?_", "\0", "\x0b", "\x1c", "\x85", "\u2028", "٣",
         "²", "\u00a0", "é", "Ⅷ", "[s]", "(2,)", "18446744073709551616", "2147483648", "536870912"]


def damaged(text, marks):
    for _ in range(rng.choice([0, 1, 1, 2, 3])):
        i = rng.randrange(len(text) + 1)
        text = text[:i] + rng.choice([*marks, "", ""]) + text[i + rng.randint(0, 2):]
    return text


def text_records():
    for _ in range(1200 * SCALE):
        text = damaged("".join(rng.choices([rng.choice(SEEDS), rng.choice(SEEDS) + ","], k=rng.choice([1, 1, 2]))),
                       MARKS)
        # A divisor of zero stops NumPy with SIGFPE, and a long double has 16 bytes there.
        if not re.search("f16|c32", text) and not re.search(r"/\s*[+-]?0*\]|/\s*[+-]?\d{8}", text):
            r, _ = record(text, rng.random() < 0.2)
            if r is not None:
                yield r


FORMAT_MARKS = [*"@=<>^!()[]{}:,0123456789 bBhHiIlLqQefdgcswxOZTuX&t?", "T{", "}", ":a:", "(2)", "٣", "²", "é", "Zd",
                "2147483647", "4294967296"]


def format_text(depth):
    out = ""
    for i in range(rng.randint(1, 4)):
        out += rng.choice(["", "", "", *"@=<>^!"]) if rng.random() < 0.5 else ""
        out += rng.choice(["", "", "", "2", "0", "11", "(3)", "(2,2)", "(1)2", "(0,4)"])
        out += rng.choice(["", "", *"@=<>^!"]) if out[-1:] == ")" else ""
        if depth and rng.random() < 0.3:
            out += "T{" + format_text(depth - 1) + "}"
        else:
            out += rng.choice("bBhHiIlLqQefdcswxxxO?") if rng.random() < 0.9 else rng.choice(["Zf", "Zd"])
        out += rng.choice(["", f":{rng.choice('abcde')}{i}:", ":f1:", ":é x:"])
    return out


def format_records():
    for _ in range(900 * SCALE):
        text = format_text(rng.choice([0, 1, 2, 3]))
        if rng.random() < 0.25:
            text = damaged(text, FORMAT_MARKS)
        d = attempt(lambda: _internal._dtype_from_pep3118(text))
        if isinstance(d, dict):
            if d["error"][0] != "OverflowError":
                yield {"format": text} | d
        elif not any(p.num in (13, 16) or p.itemsize < 0 for p in parts(d)):
            yield {"format": text} | describe(d)


def export_records():
    for _ in range(500 * SCALE):
        spec, align = struct(rng.choice([0, 1, 2])), rng.random() < 0.5
        try:
            d = make(spec, align)
        except Exception:
            continue
        if d.itemsize > 10**6 or d.itemsize == 0:
            continue
        count = [rng.choice([1, 1, 2, 5]) for _ in range(rng.choice([0, 1, 1, 2, 3]))]
        offset = 0 if d.hasobject else rng.choice([0, 0, 8, 4, 2, 1])
        step = 0 if d.hasobject else rng.choice([0, 0, 8, 4, 2, 1])
        strides = []
        for n in reversed(count):
            strides.insert(0, strides[0] * after + step if strides else d.itemsize + step)
            after = n
        if d.hasobject:
            a = np.zeros(count, d)
        else:
            buffer = np.zeros((strides[0] * count[0] if count else d.itemsize) // 8 + 2, "i8")
            a = np.ndarray(count, d, buffer, offset, strides if count else [])
        got = attempt(lambda: memoryview(a).format)
        yield {"spec": spec, "shape": count, "strides": list(a.strides), "offset": offset,
               "aligned": a.flags.aligned, "exported": got} | ({"align": True} if align else {})


def sized(r):
    """Leave out long lines: they repeat what shorter ones say."""
    return len(json.dumps(r)) < 3000


golden.MAX_SIZE *= SCALE
golden.write_records("core", "dtype_fuzz", 
                     filter(sized, itertools.chain(records(), text_records(), format_records(), export_records())))
