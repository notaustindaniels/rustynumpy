"""Dtypes made in every way NumPy has, and everything they can tell about themselves.

Structured dtypes are given as JSON trees that both this script and the Rust test turn into
dtypes, see `build`. Dtypes with a long double are left out: it is wider than double in the
NumPy that runs this script, but not in rustynumpy.
"""

import ctypes
import itertools
import random
import re
import warnings

import golden
import numpy as np
import numpy.lib.recfunctions
from numpy._core import _internal

rng = random.Random(20250717)

SCALARS = ["bool", "i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", "e", "f", "d", "F", "D",
           "q", "Q", "O", "S3", "S1", "c", "U2", "V5", "V", "S0", "M8[s]", "m8[25us]", "M8", "m8",
           ">i2", ">i4", ">f8", ">U3", ">M8[D]", ">c16", "<i4", "|u1", "=f4", ">m8[3ns]", ">q"]
NAMES = ["a", "b", "c", "x", "y", "f0", "f1", "f2", "name with space", "it's", 'say "hi"', "é",
         "", "tab\t", "a:b", "日本", "both ' and \""]


# --- building ---------------------------------------------------------------------------

def build(spec, align=False):
    """The dtype a spec stands for."""
    kind, *args = spec if isinstance(spec, list) else ("text", spec)
    if kind == "of":  # operation on another dtype
        base, op, arg = args
        d = build(base, align)
        if op == "names":
            d = copy_of(d)
            d.names = arg
            return d
        return {
            "select": lambda: d[arg],
            "order": lambda: d.newbyteorder(arg),
            "canonical": lambda: np.result_type(d),
            "times": lambda: d * arg,
            "record": lambda: np.dtype((np.record, d)),
            "repack": lambda: np.lib.recfunctions.repack_fields(d, *arg),
        }[op]()
    return np.dtype(argument(spec), align=align)


def copy_of(d):
    # Setting names changes the dtype in place, which must not hit a shared one.
    return d.newbyteorder("|") if d.names is not None else d


def argument(spec):
    """What to call np.dtype with."""
    kind, *args = spec if isinstance(spec, list) else ("text", spec)
    match kind:
        case "text":
            return args[0]
        case "list":  # [[name, title, format, shape], ...]
            out = []
            for name, title, fmt, shape in args[0]:
                item = (name if title is None else (title, name), argument(fmt))
                out.append(item if shape is None else item + (tuple(shape),))
            return out
        case "dict":  # {"names": .., "formats": .., ...}
            d = dict(args[0])
            d["formats"] = [argument(f) for f in d["formats"]]
            return d
        case "fields":  # [[name, format, offset, title], ...]
            return {name: (argument(fmt), offset) + (() if title is None else (title,))
                    for name, fmt, offset, title in args[0]}
        case "tuple":  # format and an int, a list of ints or another format
            base, item = args
            if isinstance(item, list) and all(isinstance(n, int) for n in item):
                item = tuple(item)
            elif not isinstance(item, int):
                item = argument(item)
            return (argument(base), item)
        case "of":
            return build(spec)


def leaves(d):
    if d.subdtype:
        yield from leaves(d.base)
    elif d.names is not None:
        for name in d.names:
            yield from leaves(d.fields[name][0])
    yield d.num


def attempt(f):
    try:
        return f()
    except Exception as e:
        # str(KeyError) is the repr of its message.
        return {"error": [type(e).__name__, e.args[0] if isinstance(e, KeyError) else str(e)]}


def describe(d):
    r = {
        "repr": repr(d), "str": str(d), "name": d.name, "typestr": d.str,
        "descr": attempt(lambda: str(d.descr)),
        "size": d.itemsize, "alignment": d.alignment, "flags": d.flags,
        "num": d.num, "char": d.char, "kind": d.kind, "len": len(d),
        "attrs": [d.hasobject, d.isnative, d.isalignedstruct],
        "type": f"{d.type.__module__}.{d.type.__name__}" if d.type else None,
    }
    if d.names is not None:
        r["offsets"] = [d.fields[n][1] for n in d.names]
        r["titles"] = [repr(d.fields[n][2]) if len(d.fields[n]) > 2 else None for n in d.names]
    return r


def record(spec, align=False):
    """One dtype or its error, or None if the dtype differs in rustynumpy."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        d = attempt(lambda: build(spec, align))
    r = {"spec": spec}
    if align:
        r["align"] = True
    if caught:
        r["warnings"] = [[w.category.__name__, str(w.message)] for w in caught]
    if isinstance(d, dict):
        return r | d, None
    if any(n in (13, 16) for n in leaves(d)) or malformed(d):
        return None, None
    r |= describe(d)
    if d.names is not None and d.type is np.void and not d.flags:
        del r["flags"]  # ("i4,i4", "V8") has fields, but not the flags of a structure
    if d.names is not None and d.flags & 0x08 and not d.hasobject and 19 not in leaves(d):
        del r["flags"]  # a trace of strings that were left out by dtype[[names]]
    return r, d


def malformed(d):
    """`dtype(("i4", (0,))) * 3` counts as unsized and gets a size that is not its own."""
    if d.names is not None:
        return any(malformed(d.fields[n][0]) for n in d.names)
    if d.subdtype:
        return malformed(d.base) or d.itemsize != d.base.itemsize * int(np.prod(d.shape))
    return False


# --- random structured dtypes ---------------------------------------------------------------

def random_shape():
    return [rng.choice([1, 2, 3, 0]) if rng.random() < 0.9 else 7
            for _ in range(rng.choice([1, 1, 2, 3]))]


def random_format(depth):
    p = rng.random()
    if depth and p < 0.3:
        return random_struct(depth - 1)
    if p < 0.38:
        return ["tuple", random_format(0), random_shape()]
    if p < 0.41:
        return ["tuple", ["tuple", rng.choice(["i2", ">f4", "O"]), random_shape()], [2]]
    if p < 0.46:
        return rng.choice(["i4,i2", "3i1,(2,2)>f4", "(2,)O", "i1,,i2"])
    return rng.choice(SCALARS)


def random_names(n):
    pool = NAMES if rng.random() < 0.3 else ["a", "b", "c", "d", "e", "f"]
    if rng.random() < 0.03:
        return [rng.choice(pool) for _ in range(n)]
    return rng.sample(pool, n)


def random_titles(n):
    if rng.random() < 0.8:
        return [None] * n
    return [rng.choice([None, None, f"t{i}", f"title {i}", i, "a", ""]) for i in range(n)]


def size_of(fmt, align):
    d = attempt(lambda: build(fmt, align))
    return (4, 4) if isinstance(d, dict) else (d.itemsize, d.alignment)


def random_struct(depth):
    n = rng.choice([0, 1, 1, 2, 2, 3, 3, 4, 5])
    names, titles = random_names(n), random_titles(n)
    formats = [random_format(depth) for _ in range(n)]
    route = rng.random()
    if route < 0.55:
        shapes = [random_shape() if rng.random() < 0.15 else None for _ in range(n)]
        return ["list", [list(t) for t in zip(names, titles, formats, shapes)]]
    align = rng.random() < 0.4
    offsets, end = [], 0
    for fmt in formats:
        size, alignment = size_of(fmt, align)
        step = alignment if align and rng.random() < 0.97 else 1
        gap = rng.choice([0, 0, 0, 1, 2, 5]) * step
        end = -(-end // step) * step
        if rng.random() < 0.05:
            offsets.append(rng.choice([0, max(end - step, 0), end + 1, -1]))
        else:
            offsets.append(end + gap)
        end = max(end, offsets[-1] + size)
    if rng.random() < 0.2:
        order = rng.sample(range(n), n)
        offsets = [offsets[i] for i in order]
        formats = [formats[i] for i in order]
    if route < 0.65:
        fields = [[name, fmt, off, t]
                  for name, fmt, off, t in zip(names, formats, offsets, titles)]
        if fields and rng.random() < 0.3:
            fields.append([f"t{n}", formats[0], offsets[0], f"t{n}"])
        return ["fields", [list(f) for f in {f[0]: f for f in fields}.values()]]
    d = {"names": names, "formats": formats}
    if rng.random() < 0.8:
        d["offsets"] = offsets
    if any(t is not None for t in titles):
        d["titles"] = titles
    if rng.random() < 0.4:
        d["itemsize"] = end + rng.choice([0, 1, 3, 4, 8, 16, -1])
        if align:
            d["itemsize"] = -(-d["itemsize"] // 8) * 8
    if align or rng.random() < 0.1:
        d["aligned"] = align
    return ["dict", d]


def consistent(d):
    """NumPy does not adapt the size and flags of a subarray whose base changes in canonical
    form."""
    if d.subdtype:
        new = np.result_type(d.base)
        return consistent(d.base) and (d.base.itemsize, d.base.flags) == (new.itemsize, new.flags)
    return d.names is None or all(consistent(d.fields[n][0]) for n in d.names)


def variations(spec, d):
    """Operations on a dtype."""
    def of(op, arg=None):
        return ["of", spec, op, arg]

    yield of("order", rng.choice(["S", ">", "<", "=", "|", "big", "swap", "x", ""]))
    if consistent(d):
        yield of("canonical")
    yield of("times", rng.choice([0, 1, 3, -1]))
    if d.names is None:
        return
    names = list(d.names)
    subset = rng.sample(names, rng.randint(0, len(names)))
    titles = [d.fields[n][2] for n in names if len(d.fields[n]) > 2
              if isinstance(d.fields[n][2], str)]
    if rng.random() < 0.1:
        subset += rng.choice([["nope"], subset[:1], titles[:1]])
    yield of("select", subset)
    if consistent(d):
        yield ["of", of("select", subset), "canonical", None]
    renamed = [f"n{i}" if rng.random() < 0.7 else n for i, n in enumerate(names)]
    if rng.random() < 0.1:
        renamed = rng.choice([renamed + ["z"], ["z"] * len(names), renamed[:-1]])
    yield of("names", renamed)
    yield of("record")
    yield of("repack", [rng.random() < 0.5, rng.random() < 0.5])


def respec(arg):
    """The spec for the argument in a repr."""
    if isinstance(arg, str):
        return arg
    if isinstance(arg, list):
        out = []
        for name, fmt, *shape in arg:
            title, name = name if isinstance(name, tuple) else (None, name)
            out.append([name, title, respec(fmt), list(shape[0]) if shape else None])
        return ["list", out]
    if isinstance(arg, dict):
        return ["dict", arg | {"formats": [respec(f) for f in arg["formats"]]}]
    base, item = arg
    if base in (np.record, np.void):
        return ["of", respec(item), "record", None]
    is_shape = isinstance(item, tuple) and all(isinstance(n, int) for n in item)
    return ["tuple", respec(base), list(item) if is_shape else respec(item)]


def from_repr(d):
    """A record for `eval(repr(d))`. The result can differ from `d`: the repr does not show
    `align=True` of nested dtypes, and empty names get replaced."""
    got = {}

    def dtype(arg, align=False):
        got.update(arg=arg, align=align)

    eval(repr(d), {"dtype": dtype, "numpy": np})
    r, again = record(respec(got["arg"]), got["align"])
    assert again is None or repr(again) == repr(d) or "''" in repr(d), (d, again)
    r["same"] = again is not None and again == d
    return r


FIXED = [
    # Unions of dtypes.
    ["tuple", "i4", ["list", [["a", None, "i2", None], ["b", None, ">i2", None]]]],
    ["tuple", ">i4", ["list", [["a", None, "i2", None], ["b", None, "i2", None]]]],
    ["tuple", "f8", "i4,f4"], ["tuple", "V8", "i4,f4"], ["tuple", "V", "i4,f4"],
    ["tuple", "S", "i4,f4"], ["tuple", "S8", "i4,f4"], ["tuple", "U", "i4,f4"],
    ["tuple", "U2", "i4,>f4"], ["tuple", "V9", "i4,f4"], ["tuple", "O", "i4,f4"],
    ["tuple", "O", ["list", [["a", None, "O", None]]]], ["tuple", "O", "O,"],
    ["tuple", "O", ["list", [["a", None, "i8", None]]]],
    ["tuple", "V8", ["list", [["a", None, "O", None]]]],
    ["tuple", "i8", ["list", [["a", None, "O", None]]]],
    ["tuple", "V", ["list", [["a", None, "O", None]]]], ["tuple", "O", "O"], ["tuple", "O", "i8"],
    ["tuple", "i8", "O"], ["tuple", "O", "V8"], ["tuple", "i4", "i4"], ["tuple", "i4", "f4"],
    ["tuple", "i4", "xx"], ["tuple", "S", "xx"], ["tuple", "S", "T"], ["tuple", "i4", "T"],
    ["tuple", "T", "S16"], ["tuple", "T", 2], ["tuple", "T", [2, 3]], ["tuple", "V", "S5"],
    ["tuple", "i4,i4", "V8"], ["tuple", "i4,i4", "V"], ["tuple", "i4,i4", "i2,i2,i4"],
    ["tuple", ["tuple", "i4", [2]], "i8,"], ["tuple", ["tuple", "i4", [2]], "V8"],
    ["tuple", "V8", ["tuple", "i4", [2]]], ["tuple", "M8[s]", "i4,i4"], ["tuple", "xx", 3],
    # Sizes and shapes.
    *(["tuple", base, item] for base in ["S", "U", "V", "i4", "S3", "V0", "i4,i2", "M8"]
      for item in [0, 1, 7, -1, 2**29 - 1, 2**29, 2**31 - 1, 2**31, 2**63 - 1, 2**63, 10**30,
                   [], [0], [3], [2, 3], [-1], [2, -1], [2**31], [2**70], [1] * 64, [1] * 65,
                   [2**31 - 1, 2**31 - 1], [0, 2**31 - 1, 2**31 - 1], [2**31 - 1, 2**31 - 1, 0],
                   [2**31 - 1, 2**31 - 1, 2**31 - 1, 0], [2**20, 2**20], [0, -1]]),
    # Lists of fields.
    ["list", []], ["list", [["", None, "i4", None], ["", None, "i4", None]]],
    ["list", [["f1", None, "i4", None], ["", None, "i4", None]]],
    ["list", [["", "t", "i4", None]]], ["list", [["", 1, "i4", None]]],
    ["list", [["", "", "i4", None]]], ["list", [["a", 1, "i4", None]]],
    ["list", [["a", None, "i4", None], ["b", "a", "i4", None]]],
    ["list", [["a", "b", "i4", None], ["b", None, "i4", None]]],
    ["list", [["a", "t", "i4", None], ["b", "t", "i4", None]]],
    ["list", [["a", "a", "i4", None]]], ["list", [["a", None, "T", None]]],
    ["list", [["a", None, "T", [2]]]], ["list", [["a", None, "S", [3]]]],
    ["list", [["a", None, "nope", None], ["a", None, "i4", None]]],
    # Dicts.
    ["dict", {"names": [], "formats": []}], ["dict", {"names": [], "formats": [], "itemsize": 8}],
    ["dict", {"names": ["a"], "formats": ["T"]}],
    ["dict", {"names": ["a", "a"], "formats": ["i4", "i4"]}],
    ["dict", {"names": ["a", "b"], "formats": ["i4", "i4"], "titles": ["b", "a"]}],
    ["dict", {"names": ["a", "b"], "formats": ["i4", "i4"], "titles": ["c", "c"]}],
    ["dict", {"names": ["a", "b"], "formats": ["i4", "i4"], "titles": ["a", None]}],
    ["dict", {"names": ["", "b"], "formats": ["i4", "i4"]}],
    ["dict", {"names": ["a"], "formats": ["i4"], "offsets": [2]}],
    ["dict", {"names": ["a"], "formats": ["i4"], "offsets": [2], "aligned": True}],
    ["dict", {"names": ["a"], "formats": ["i4"], "itemsize": 6, "aligned": True}],
    ["dict", {"names": ["a"], "formats": ["i4"], "itemsize": 3}],
    ["dict", {"names": ["a"], "formats": ["i4"], "itemsize": -1}],
    ["dict", {"names": ["a"], "formats": ["i4"], "itemsize": 2**31}],
    ["dict", {"names": ["a"], "formats": ["i4"], "offsets": [-1]}],
    ["dict", {"names": ["a"], "formats": ["i4"], "offsets": [2**31]}],
    ["dict", {"names": ["a"], "formats": ["i4"], "offsets": [2**70]}],
    ["dict", {"names": ["a", "b"], "formats": ["O", "i4"], "offsets": [0, 4]}],
    ["dict", {"names": ["a", "b"], "formats": ["i4", "O"], "offsets": [4, 0]}],
    ["dict", {"names": ["a", "b"], "formats": ["O", "O"], "offsets": [0, 0]}],
    ["dict", {"names": ["a", "b"], "formats": ["O", "O"], "offsets": [8, 0]}],
    ["dict", {"names": ["a", "b"], "formats": ["O", "V0"], "offsets": [0, 0]}],
    ["dict", {"names": ["a", "b"], "formats": ["O", "V0"], "offsets": [8, 12]}],
    ["dict", {"names": ["a", "b"], "formats": ["i4", "i2"], "offsets": [0, 0]}],
]


def struct_records():
    pool = []

    def add(spec, align=False):
        r, d = record(spec, align)
        if r is None:
            return
        if d is not None:
            pool.append((r, d))
        records.append(r)
        return d

    records = []
    for spec in FIXED:
        add(spec)
        add(spec, True)
    for text in SCALARS + ["T", "(2,3)>i4", "i4,>i2,O", "()i4", "2S", "0i4"]:
        d = add(text)
        for order in ["S", ">", "<", "=", "|", "i", "I", "b", "B", "l", "L", "n", "N", "s", "",
                      "x", "é", "it's"]:
            add(["of", text, "order", order])
        for n in [-(2**63), -1, 0, 1, 5, 2**31]:
            add(["of", text, "times", n])
        for op, arg in [("select", ["a"]), ("names", ["a"])]:
            add(["of", text, op, arg])
    for _ in range(2600):
        spec = random_struct(2)
        align = rng.random() < 0.4
        d = add(spec, align)
        if d is None:
            continue
        if rng.random() < 0.35:
            records.append(from_repr(d))
        if rng.random() < 0.35:
            for v in variations(spec, d):
                add(v, align)
    # `==` divides the dtypes into classes.
    classes = []
    for r, d in pool:
        if 2056 in leaves(d) and d.names is not None:
            continue  # structures with a StringDType are not even equal to copies
        for i, other in enumerate(classes):
            if d == other:
                r["class"] = i
                break
        else:
            r["class"] = len(classes)
            classes.append(d)
    return records


# --- text ---------------------------------------------------------------------------------------

TOKENS = ["<", ">", "=", "|", "i4", "i2", "f8", "u1", "c8", "S", "U", "V", "S5", "U3", "V4", "O",
          "M8", "m8", "[s]", "[25ms]", "[us]", "[", "]", "[3]", "(2,)", "(2,3)", "(2)", "()", "(",
          ")", ",", ",", ",", " ", " ", "2", "3", "0", "10", "07", "float64", "int", "bool", "str",
          "T", "x", "?", "b", "l", "q", ".", "\t", "\n", "\xa0", "é", "datetime64", "timedelta64",
          "/3", "-", "+", "\0", "e"]
WORDS = """bool bool_ bool8 int8 byte uint8 ubyte int16 short uint16 ushort int32 intc uint32 uintc
    int64 long uint64 ulong int int_ uint intp uintp longlong ulonglong float16 half float32 single
    float64 double float complex64 csingle complex128 cdouble complex object object_ bytes bytes_
    str str_ unicode unicode_ void datetime64 timedelta64 string string_ int0 uint0 void0 object0
    str0 bytes0 Bool Float64 int128 float80 cfloat complex_ float_ singlecomplex longfloat
    longcomplex clongfloat a a5 a10 S S0 S1 S10 S010 S+5 S-5 S5x U U0 U5 V V0 V5 b1 b2 b4 ?1 ?4 i0
    i1 i2 i3 i4 i5 i8 i04 i16 u1 u2 u4 u8 u16 f1 f2 f4 f8 f64 c1 c4 c8 c16 c64 O O1 O4 O8 O16 M M8 M9
    M4 M08 m m8 m4 T T16 F4 d8 l4 q8 p8 S2147483647 S2147483648 S99999999999999999999 U536870911
    U536870912 V2147483647 V2147483648 i2147483648 xyz np.int8 numpy.int8 rec record StringDType
    generic number integer floating inexact character flexible""".split()
SHAPES = """1i4 2i4 0i4 (1)i4 (2)i4 (2,)i4 ()i4 (2,3)i4 (2,3,)i4 (,)i4 (2,,3)i4 (2 3)i4 (2 3,)i4
    2,3i4 (2i4 2)i4 ((2))i4 (2)3i4 3(2)i4 (2,3)S (2,3)S4 3S 3U 3V 3M8[s] 3O 3T (3,)T 01i4 00i4 (01)i4
    (01,)i4 (00,)i4 >2i4 >2>i4 >2<i4 =2<i4 <2=i4 |2i4 |2<i4 2>i4 (2147483647,)i4 (2147483648,)i4
    2147483648i1 99999999999999999999i1 (99999999999999999999,)i1 (2,2147483647)i4 2S3,2 i4, i4,, ,i4
    , ,, i4,i4 i4,i4, i4,(2,3)f8 (2,3)f8,i4,3S5 i4;f8 i4-f8 i4,f8;i2 i4,xyz M8[s],m8[3D] M8[s,i4 i4]
    i4,[s] [s] [s],i4 i4[s] S3[a,b] S3[a,b],i4 >i4,<i4 >i4,=i4,|i4,i4 2 (2,3) () >() ()() >()i4 (2)
    (2) , 5S,3U,4V bool,object,float64 1bool ,, i4,i4,i4,i4,i4,i4,i4,i4,i4,i4,i4,i4""".split()
SPACED = [" i4", "i4 ", " ", "", "  i4,  i4 ", "i4 , i4", "i4 ,i4 ,", "i4 i4", "( 2 , 3 ) i4",
          "2 i4", " 2i4", "2  ,3i4", "(2) , 3", "\ti4", "i4\t,\n i2", "i4,i2\n", "i4,i2 \n\n",
          "i4\x1c,i2", "i4\u3000,i2\u2003", "i4\u200b,i2", "M8 [s]", "M8[s] ", "S 5", "f 4", "M 8",
          "S\x005", "S5\x00", "i4\x00", "\x00", "i\x00", "S\n5", "S\x1c5", "(2 )i4", "( 2)i4", "( )i4",
          "'", "it's", 'a"b\'c', "\\", "é", "ü4", "日本", "\u200b", "\U0001f600", "i4,é", "S５",
          "(" + ",".join(["1"] * 64) + ")i1", "(" + ",".join(["1"] * 65) + ")i1",
          "1" * 4300 + "i1", "1" * 4301 + "i1", "(" + "2" * 5000 + ",)i1"]
UNITS = ["Y", "M", "W", "D", "h", "m", "s", "ms", "us", "μs", "ns", "ps", "fs", "as", "generic", "B"]


def datetime_texts():
    for prefix in ["M8", "m8", "datetime64", "timedelta64", ">M8", "<m8", "=M8", "|M8"]:
        for u in UNITS:
            yield f"{prefix}[{u}]"
    for u in UNITS:
        for n in ["1", "25", "0", "-1", "007", " 3", "+3", "2147483647", "2147483648"]:
            yield f"M8[{n}{u}]"
        for den in [1, 2, 3, 4, 7, 10, 12, 24, 52, 60, 100, 1000, 3600, 10**6, -2]:
            yield f"m8[{u}/{den}]"
            yield f"m8[6{u}/{den}]"
    for tail in ["[", "[]", "[s", "s]", "s", "[s]s", "[s]]", "[[s]]", "[ s]", "[s ]", "[3]", "[/3]",
                 "[s/]", "[s/x]", "[s/3", "[s/3x]", "[s/3]x", "x", "[x]", "[S]", "0", "[é]", "[3s",
                 "[99999999999999999999s]", "[s/4294967298]", "[s/4294967297]", "[s, 3]", "[,]"]:
        for prefix in ["M8", "m8", "datetime64", ">timedelta64"]:
            yield prefix + tail


def random_text():
    if rng.random() < 0.5:
        return "".join(rng.choices(TOKENS, k=rng.randint(1, 6)))
    # A small change to something valid.
    text = rng.choice(WORDS + SHAPES + ["(2,3)f8, i4, 3S5", ">i4,M8[25s]", "3i4,(1,)>U5"])
    i = rng.randrange(len(text) + 1)
    insert = rng.choice(["", rng.choice("<>=|()[],. 0123\t iSUVf")])
    return text[:i] + insert + text[i + rng.randint(0, 1):]


def text_records():
    texts = [o + chr(c) for o in ["", "<", ">", "=", "|"] for c in range(128)]
    texts += [o + w for o in ["", "<", ">", "|"] for w in WORDS]
    texts += SHAPES + SPACED + list(datetime_texts())
    texts += [random_text() for _ in range(4000)]
    for text in dict.fromkeys(texts):
        r, d = record(text)
        if r is not None:
            if d is not None and d.num not in (21, 22) and not re.match("[ 0-9(]", text):
                r["builtin"] = d.isbuiltin
            # Longer texts repeat their fields in every property.
            if d is not None and d.names is not None:
                for key in ["descr", "titles", "type", "kind", "num"]:
                    del r[key]
            yield r
        if d is not None and d.names is not None and rng.random() < 0.3:
            yield record(text, True)[0]


def literal_records():
    """Every repeat count of up to six characters."""
    allowed = re.compile(_internal.format_re.pattern.split("(?P<repeats>")[1].split(")(?P<o")[0])
    groups = {}
    for n in range(1, 7):
        for chars in itertools.product("(),0 1", repeat=n):
            text = "".join(chars)
            if not allowed.fullmatch(text):
                continue
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                got = attempt(lambda: np.dtype([("a", text + "V1")])["a"])
            if isinstance(got, dict):
                key = got["error"]
            else:
                key = list(got.shape) if got.subdtype else None
            groups.setdefault(golden.json.dumps([key, len(caught)]), []).append(text)
    for key, texts in groups.items():
        yield {"result": golden.json.loads(key)[0], "warnings": golden.json.loads(key)[1],
               "texts": texts}


# --- buffer formats -----------------------------------------------------------------------------

FORMATS = """b i l q ? B H I L Q e f d Zf Zd O c s w x 3s 3w 3x 0s 0x 4c 3i 0i n N u & t X y Z Zx ZZ
    =n =g =Zg =l =L =q >l !h !i >Zd <Zf @l ^l i> i>b >i< bi b1xi b2xi b7xi ^bi =bi x3T{xi} ^x3T{xi} ix
    ixx ixxx ixxxx i7x ^ix ^i7x T{b:a:xxxi:b:T{b:f0:=i:f1:}:sub:xxxi:c:}
    T{b:a:=i:b:b:c:b:d:b:e:T{b:f0:xxxi:f1:}:sub:} T{b:a:xxxi:b:3b:c:xi:d:} @T{^i}xi (3)T{ix}
    (3,2)T{ix} 2T{ix} 1T{ix} (1)T{ix} (0)T{ix} (1,1)T{bi} (2)T{ib} 4c4s (0)I:a:f:b: (0)I:b:f:a: ii
    ii:f0: i:f0: i:f1:i i:a:i:a: T{i:a:} T{i} T{} T{T{i}} T{i i:x: T{i}} } i} {i} T T{ Ti (2 (2) (2)i:
    (2)i:a (2,)i (,)i ()i (a)i (2,3)i (-1)i (+2)i (1_0)i (1__0)i ( 2 , 3 )i (2)(3)i (99999999999)i
    99999999999i 9999999999s 536870912w 2147483648x 2147483647s @ = i@ i= 1 i1 i:a:b i:a:b:c i:: i:é:
    é i:a_b: 3é >T{h:a:l:b:} T{>h:a:i:b:}i =T{b:a:q:b:}q:c: @T{b:a:q:b:}q:c: x:pad: 3x:pad:i xxxx x xi
    T{xi} T{x:a:i} bh bq bZd b(2)Zd ^b(2)Zd @b(2)d:x:h:y: =b(2)d:x:h:y: b:a:i2x:b: 2(2)i (2)2i 2T{b}i
    i;b i,b d* -i +i 0T{i} 0T{ix} (0)T{bi}i 3T{=ix}@i T{b}T{i}T{b} O:a:i:b: 3O (2)O:a:b (2)3s:a:
    T{T{T{b:a:}:b:}:c:} T{b:a:T{b:a:i:b:}:b:x} T{b:a:T{b:a:i:b:}:b:}i T{(2)T{bi}:a:b:b:}""".split()
FORMAT_TOKENS = ["b", "h", "i", "q", "d", "Zf", "e", "?", "O", "3s", "2w", "x", "xx", "3x", "c", "l",
                 "(2)", "(1)", "(2,3)", "2", "0", "@", "=", "<", ">", "^", "!", "T{", "}", "}",
                 ":a:", ":b:", ":f0:", " ", ":", ",", "Z", "B"]
SPACED_FORMATS = ["", " ", " i ", "i i", "i :a b: i", "T{ i : a : }", "i\n", "i:a\tb:", "3 i", "( 2 )i",
                  "Z f", "\x0bi", "i\x0c:\x0c:", "Z", "@Z", "i:a b"]


def random_format_string():
    if rng.random() < 0.4:
        return "".join(rng.choices(FORMAT_TOKENS, k=rng.randint(1, 7)))

    def item(depth):
        text = rng.choice(["", "", "", "(2)", "(2,3)", "(1)"]) + rng.choice(["", "", "", *"@=<>^!"])
        if depth and rng.random() < 0.3:
            text += rng.choice(["", "", "2", "1"]) + "T{" + items(depth - 1) + "}"
        else:
            text += rng.choice(["", "", "", "1", "2", "3"]) + rng.choice(FORMAT_TOKENS[:16])
        if text[-1] == "x":
            return text
        return text + rng.choice(["", f":{rng.choice('abcdefgh')}:"])

    def items(depth):
        return "".join(item(depth) for _ in range(rng.randint(1, 4)))

    return items(2)


class PyBuffer(ctypes.Structure):
    """`Py_buffer`"""
    _fields_ = [
        ("buf", ctypes.c_void_p), ("obj", ctypes.c_void_p), ("len", ctypes.c_ssize_t),
        ("itemsize", ctypes.c_ssize_t), ("readonly", ctypes.c_int), ("ndim", ctypes.c_int),
        ("format", ctypes.c_char_p), ("shape", ctypes.POINTER(ctypes.c_ssize_t)),
        ("strides", ctypes.POINTER(ctypes.c_ssize_t)),
        ("suboffsets", ctypes.POINTER(ctypes.c_ssize_t)), ("internal", ctypes.c_void_p),
    ]


MEMORY = ctypes.create_string_buffer(64)
MEMORY_ADDRESS = ctypes.addressof(MEMORY)
memoryview_from_buffer = ctypes.pythonapi.PyMemoryView_FromBuffer
memoryview_from_buffer.restype = ctypes.py_object
memoryview_from_buffer.argtypes = [ctypes.c_void_p]


def import_format(text, itemsize):
    """The dtype of an empty buffer with this format. NumPy crashes for a wrong itemsize."""
    zero, step = (ctypes.c_ssize_t * 1)(0), (ctypes.c_ssize_t * 1)(itemsize)
    data = ctypes.create_string_buffer(text.encode())
    buffer = PyBuffer(
        buf=MEMORY_ADDRESS, itemsize=itemsize, ndim=1, shape=zero, strides=step,
        format=ctypes.cast(data, ctypes.c_char_p),
    )
    view = memoryview_from_buffer(ctypes.addressof(buffer))
    return np.array(view, copy=False).dtype


def format_records():
    texts = FORMATS + SPACED_FORMATS + [random_format_string() for _ in range(2500)]
    for text in dict.fromkeys(texts):
        spec, in_name = "", False
        for c in text:
            in_name ^= c == ":"
            if in_name or c not in " \t\n\v\f\r":
                spec += c
        guess = single_format(text)
        if guess is None:
            guess = attempt(lambda: _internal._dtype_from_pep3118(spec))
        r = {"format": text}
        try:
            d = import_format(text, 1 if isinstance(guess, dict) else guess.itemsize)
        except ValueError as e:
            cause = e.__cause__
            message = cause.args[0] if isinstance(cause, KeyError) else str(cause)
            yield r | {"error": ["ValueError", str(e)], "cause": [type(cause).__name__, message]}
            continue
        if not isinstance(guess, dict) and guess.subdtype:
            d = guess  # arrays do not keep subarray dtypes
        if not any(n in (13, 16) for n in leaves(d)):
            yield r | {k: v for k, v in describe(d).items()
                       if k in ("repr", "size", "num", "offsets", "alignment")}


def single_format(text):
    """What a format with a single number should give; needed for its size."""
    m = re.fullmatch(r"([@^=<>!]*)(Z?[?bBhHiIlLqQefd]|Z[?bBhHiIlLqQe]|n|N)([@^=<>!]*)", text)
    if not m:
        return None
    before, letter, _ = m.groups()
    native = not before or before[-1] in "@^"
    if letter in "nN" and not native:
        return None
    if letter[0] == "Z" and letter[1] not in "fd":
        letter = letter[1]
    if not native:
        letter = {"l": "i", "L": "I"}.get(letter, letter)
    return np.dtype({"Zf": "F", "Zd": "D"}.get(letter, letter))


EXPORTS = ["b", "?", "h", "i", "l", "q", "I", "L", "Q", "e", "f", "d", "F", "D", "O", "S4", "S", "U3",
           "U", "V3", "V", "c", ">i4", ">i8", ">q", ">f8", ">c16", ">U2", "M8[s]", "m8", "T", ">e",
           "i4,O", "i1,i4", "i1,>i4,i8", "i4,M8[s]", "i4,T", "(2,3)i4,i1"]


def export_records():
    def emit(spec, align, shape, offset, step):
        d = attempt(lambda: build(spec, align))
        if isinstance(d, dict) or any(n in (13, 16) for n in leaves(d)) or d.subdtype:
            return None
        if d.hasobject and (offset % 8 or step):
            return None
        if d.itemsize == 0 and step:
            return None
        n = int(np.prod(shape)) * (d.itemsize + step) + offset
        if d.hasobject:
            a = np.zeros(shape, d)
        else:
            strides = [d.itemsize + step]
            for m in shape[:0:-1]:
                strides.insert(0, strides[0] * m)
            buffer = np.zeros(n // 8 + 2, "i8")
            assert buffer.ctypes.data % 8 == 0
            a = np.ndarray(shape, d, buffer, offset, strides if shape else [])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            got = attempt(lambda: memoryview(a).format)
        if isinstance(got, dict) and "ndarray is not" in got["error"][1]:
            return None
        r = {"spec": spec, "shape": list(shape), "strides": list(a.strides),
             "offset": 0 if d.hasobject else offset, "aligned": a.flags.aligned, "format": got}
        if align:
            r["align"] = True
        return r

    specs = EXPORTS + [random_struct(2) for _ in range(900)]
    for spec in specs:
        for _ in range(4 if isinstance(spec, str) else 1):
            shape = rng.choice([(), (3,), (3,), (2, 3), (1,), (0,)])
            r = emit(spec, rng.random() < 0.5, shape, rng.choice([0, 0, 0, 1, 2, 4, 8]),
                     rng.choice([0, 0, 0, 1, 4, 8]))
            if r is not None:
                yield r


# --- the rest -------------------------------------------------------------------------------------

def ctypes_records():
    """Structures with `_pack_`."""
    types = {"b": ctypes.c_int8, "h": ctypes.c_int16, "i": ctypes.c_int32, "q": ctypes.c_int64,
             "f": ctypes.c_float, "d": ctypes.c_double, "?": ctypes.c_bool}
    for _ in range(200):
        fields = []
        for i in range(rng.randint(1, 5)):
            char = rng.choice(list(types))
            n = rng.choice([None, None, None, 1, 3])
            fields.append((f"x{i}", char, n))
        pack = rng.choice([1, 2, 4, 8, 16])
        body = {"_pack_": pack, "_layout_": "ms", "_fields_": [
            (name, types[char] if n is None else types[char] * n) for name, char, n in fields]}
        cls = type("Structure", (ctypes.Structure,), body)
        # c_int64 is c_long, whose dtype is int64 like that of "q".
        d = np.dtype(cls)
        yield {"kind": "ctypes", "fields": fields, "pack": pack, "itemsize": ctypes.sizeof(cls),
               "repr": repr(d)}


def missing_value_records():
    nan = float("nan")
    objects = [("none given",), (nan,), (float("inf") - float("inf"),), (None,), ("a",), ("a",),
               ("it's",), ("",), ("nan",)]
    dtypes = []
    for na in objects:
        for coerce in [True, False]:
            kwargs = {} if na == ("none given",) else {"na_object": na[0]}
            d = np.dtypes.StringDType(coerce=coerce, **kwargs)
            dtypes.append(d)
            kind = "absent" if not kwargs else "nan" if na[0] != na[0] else "value"
            yield {"kind": "string", "na": [kind, na[0] if kind == "value" else None],
                   "coerce": coerce, "repr": repr(d), "str": str(d), "typestr": d.str,
                   "name": d.name, "descr": str(d.descr),
                   "equal": [bool(d == other) for other in dtypes]}


def legacy_records():
    n = 0
    while n < 150:
        spec = random_struct(1)
        d = attempt(lambda: build(spec))
        if isinstance(d, dict):
            continue
        n += 1
        with np.printoptions(legacy="1.21"):
            yield {"kind": "legacy", "spec": spec, "repr": repr(d), "str": str(d)}


def class_records():
    values = {"S": b"abc", "U": "abc", "V": b"abc", "M": "2001-02-03", "m": 5}
    for text in ["S", "S0", "S1", "0S", "S3", "U", "<U", ">U", "U1", "V", "V0", "V2", "M8", ">M8",
                 "M8[s]", "M8[generic]", "m8", "timedelta64", "datetime64", "datetime64[us]", "str",
                 "bytes", "void", "i4", "f8", "O", "?", "V3", "bool", ">i2"]:
        d = np.dtype(text)
        value = np.array([values.get(d.kind, 1)], "M8[D]" if d.kind == "M" else
                         "m8[D]" if d.kind == "m" else None)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            new = np.array(value if d.kind in "Mm" else value.tolist(), dtype=text).dtype
        # A class takes over what the values need.
        yield {"kind": "class", "text": text, "is_class": new != d}


def interface_records():
    class Interface:
        def __init__(self, typestr, descr):
            self.__array_interface__ = {"typestr": typestr, "shape": (0,), "version": 3,
                                        "data": (MEMORY_ADDRESS, False)}
            if descr is not None:
                self.__array_interface__["descr"] = to_descr(descr)

    def to_descr(fields):
        out = []
        for name, title, descr, *shape in fields:
            item = (name if title is None else (title, name),
                    descr if isinstance(descr, str) else to_descr(descr))
            out.append(item + tuple(tuple(s) for s in shape))
        return out

    cases = [
        ["<i4", None], [">f8", [["", None, ">f8"]]], ["<i4", [["a", None, "<i4"]]], ["|V8", None],
        ["|V8", [["", None, "|V8"]]], ["|V8", [["", None, "<i8"]]], ["|V8", [["a", None, "|V8"]]],
        ["|V8", [["a", None, "<i4"], ["", None, "|V4"]]], ["|V8", [["", None, "|V8"], ["b", None, "|V0"]]],
        ["|V9", [["a", None, "|i1"], ["", None, "|V3"], ["b", "title", ">i4"], ["", None, "|V1"]]],
        ["|V24", [["a", None, "<i4", [2, 3]]]], ["|V8", [["a", None, [["x", None, "<i4"], ["y", None, "|V4"]]]]],
        ["|V8", [["f1", None, "<i4"], ["", None, "|V4"]]], ["|V8", [["a", None, "nope"]]],
        ["nope", None], ["|S5", [["a", None, "|S5"]]], ["|V4", [["a", None, "<i2"], ["a", None, "<i2"]]],
        ["|V16", [["", "t", "<i4"], ["", None, "|V12"]]], ["|V0", []], ["<M8[ns]", None], ["|O", None],
    ]
    for typestr, descr in cases:
        got = attempt(lambda: repr(np.asarray(Interface(typestr, descr)).dtype))
        yield {"kind": "interface", "typestr": typestr, "descr": descr, "result": got}


def user_records():
    """A dtype of the old C API and one of the new."""
    from numpy._core._multiarray_umath import _get_sfloat_dtype
    from numpy._core._rational_tests import rational

    for name, d in [("rational", np.dtype(rational)), ("sfloat", _get_sfloat_dtype()(1.0))]:
        yield {"kind": "user", "name": name, "itself": describe(d) | {"builtin": d.isbuiltin},
               "field": attempt(lambda: repr(np.dtype([("a", d)]))),
               "subarray": attempt(lambda: repr(np.dtype((d, (3,))))),
               "swapped": attempt(lambda: d.newbyteorder().str),
               "union": attempt(lambda: repr(np.dtype((d, "i4,i4")))),
               "buffer": attempt(lambda: memoryview(np.zeros(2, d)).format)}


def access_records():
    """`dtype[key]` for one field."""
    specs = [
        "i4", "3i2", ["list", []], ["list", [["a", None, "i1", None], ["b", None, "f4", [3]]]],
        ["list", [["a", "title", "O", None], ["it's", None, ["list", [["x", None, ">i2", None]]],
                                              None]]],
        ["dict", {"names": ["y", "x"], "formats": ["U3", "u1"], "offsets": [4, 0],
                  "titles": [None, 7]}],
    ]
    for spec in specs:
        d = build(spec)
        for key in ["a", "b", "x", "title", "it's", "", "nope", 0, 1, 2, -1, -2, -3, 2**40]:
            got = attempt(lambda: repr(d[key]))
            yield {"kind": "access", "spec": spec, "key": key, "result": got}


def metadata_records():
    """Metadata shows up in `descr` only."""
    plain = np.dtype("<i4", metadata={"a": 1})
    for name, d in [("plain", plain), ("field", np.dtype([("x", plain), ("y", "f4")])),
                    ("subarray", np.dtype([("x", plain, (2,))])),
                    ("struct", np.dtype([("x", "i4")], metadata={"a": 1}))]:
        yield {"kind": "metadata", "name": name, "repr": repr(d), "descr": attempt(
            lambda: str(d.descr)), "equal": bool(d == copy_without_metadata(d))}


def copy_without_metadata(d):
    return np.dtype(eval(repr(d), {"dtype": np.dtype}))


def other_records():
    yield from access_records()
    yield from metadata_records()
    yield from ctypes_records()
    yield from missing_value_records()
    yield from legacy_records()
    yield from class_records()
    yield from interface_records()
    yield from user_records()


golden.write_records("core", "dtype_struct", struct_records())
golden.write_records("core", "dtype_text", text_records())
golden.write_records("core", "dtype_literal", literal_records())
golden.write_records("core", "dtype_format", format_records())
golden.write_records("core", "dtype_export", export_records())
golden.write_records("core", "dtype_other", other_records())
