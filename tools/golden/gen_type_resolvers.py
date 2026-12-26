"""Golden tables: which dtypes the ufuncs choose for which operands.

* `type_resolvers`: the C functions of ufunc_type_resolution.c, called directly.
* `user_type_resolvers`: the same with loops registered at run time, for the user dtype
  `rational` (code `r`) and for structures.
* `resolve_dtypes`: `ufunc.resolve_dtypes`, the whole way from operands to loop.
* `random_resolve_dtypes`: the same for operands of more kinds, all of them random.

The first record holds all outcomes; `"r"` of the others indexes it, one entry for each
element of the product of the lists in `"ops"` (last operand fastest). See `code` for the
names of dtypes.
"""

import itertools
import re
import sys

import golden
import numpy as np
from legacy_resolver import forget, resolve
from numpy._core import _multiarray_umath as compiled
from numpy._core import _rational_tests, _struct_ufunc_tests

rng = np.random.default_rng(2024)
WEAK = {"int": int, "float": float, "complex": complex}
CASTINGS = ["no", "equiv", "safe", "same_kind", "unsafe"]


def code(d):
    """Text that tells apart everything that matters: type number, unit, order, size."""
    if d is None:
        return "-"
    if isinstance(d, type):
        return d.__name__
    if d.names is not None:
        text = "{" + ",".join(f"{n}:{code(d[n])}@{d.fields[n][1]}" for n in d.names) + f"}}{d.itemsize}"
    elif d.char in "SV":
        text = f"{d.char}{d.itemsize}"
    elif d.char == "U":
        text = f"U{d.itemsize // 4}"
    elif d.char in "mM":
        text = d.char + d.str[3:]
    else:
        text = d.char
    return (">" if d.byteorder == ">" else "") + text + ("#" if d.metadata else "")


def dtype(text):
    if text == "-":
        return None
    if text in WEAK:
        return WEAK[text]
    if text not in _dtypes:
        if text.endswith("#"):
            d = np.dtype(dtype(text[:-1]), metadata={"a": 1})
        elif text.startswith("{"):
            d = STRUCTS[text]
        elif text == "r":
            d = np.dtype(_rational_tests.rational)
        else:
            d = np.dtype(re.sub(r"([mM])(?=\[|$)", r"\g<1>8", text))
        assert code(d) == text, (code(d), text)
        _dtypes[text] = d
    return _dtypes[text]


STRUCTS = {
    code(d): d
    for d in [
        np.dtype("i4,f8"),
        np.dtype("u8,u8,u8"),
        np.dtype(">u8,>u8,>u8"),
        np.dtype("u4,u4,u4"),
        np.dtype({"names": ["a", "b"], "formats": [">i2", "f4"], "offsets": [2, 8]}),
        np.dtype([("a", "i4")]),
        np.dtype([("a", ">f8")]),
        np.dtype([("a", "f8"), ("b", "m8[s]")]),
        np.dtype([("x", "S3"), ("y", "?")]),
    ]
}
_dtypes = {}
# Messages hold dtypes as `<<code>>`: their text form is tested elsewhere.
DTYPE_REPR = re.compile(r"dtype\(('[^']*'|\[.*?\]|\{.*?\}|rational)\)")
NAMES_IN_REPR = {"dtype": np.dtype, "rational": _rational_tests.rational}


def find(name):
    """The ufunc of that name."""
    for module in [compiled, _rational_tests, _struct_ufunc_tests]:
        if hasattr(module, name):
            return getattr(module, name)
    raise KeyError(name)


class Table:
    def __init__(self, topic, call):
        self.topic, self.call = topic, call
        self.outcomes, self.records = {}, []

    def outcome(self, name, ops, casting, signature, **options):
        operands = [dtype(o) for o in ops]
        if signature is not None:
            signature = tuple(s and (dtype(s) if s == "r" else np.dtype(s)) for s in signature)
        try:
            out = self.call(find(name), casting, operands, signature, **options)
            text = " ".join(code(d) for d in out)
        except Exception as e:
            kind = type(e).__qualname__
            if kind not in golden._EXCEPTIONS or kind == "AssertionError":
                raise
            cause = e.__cause__
            text = f"!{kind}: {e}" + (f"|{type(cause).__qualname__}: {cause}" if cause else "")
            text = re.sub(rf"ufunc ('?){name}\b", r"ufunc \1{u}", text)
            text = text.replace(f"'{name}'", "'{u}'")
            text = DTYPE_REPR.sub(lambda m: f"<<{code(eval(m[0], NAMES_IN_REPR))}>>", text)
        return self.outcomes.setdefault(text, len(self.outcomes))

    def add(self, name, ops, casting="same_kind", signature=None, **options):
        """All combinations; `ops` has a list of operands, or one operand, for each."""
        lists = [o if isinstance(o, list) else [o] for o in ops]
        sig = None if signature is None else [None if s == "-" else s for s in signature]
        r = [self.outcome(name, c, casting, sig, **options) for c in itertools.product(*lists)]
        self.records.append(
            {"u": name, "c": casting, "s": sig, "ops": [" ".join(x) for x in lists], "r": r}
            | {key: True for key in options}
        )

    def save(self):
        cases = sum(len(r["r"]) for r in self.records)
        print(f"{self.topic}: {cases} cases, {len(self.outcomes)} outcomes")
        golden.write_records("core", self.topic, [{"outcomes": list(self.outcomes)}, *self.records])


NUMBERS = list("?bBhHiIlLqQefdFD")
SMALL = ["?", "b", "B", "h", "L", "e", "f", "d", "F", "D", "O"]
TIMES = """m m[ms] m[s] m[7h] m[D] m[M] m[Y] >m[s] M M[ns] M[25s] M[D] M[M] >M[s]""".split()
OTHERS = ["S5", "U3", ">U3", "O", "V8", "{f0:i@0,f1:d@4}12", "{a:>h@2,b:f@8}12"]
ARRAYS = NUMBERS + [">i", ">d"] + TIMES + OTHERS
MANY = ARRAYS + list(WEAK)
SOME = ["?", "b", "H", "l", "L", "f", "d", "D", ">d", "m[s]", "m[D]", "M[s]", "U3", "O", "V8"] + list(WEAK)
META = ["d", "d#", "f#", "m[s]", "m[s]#", "M[D]#", "l#", "U3#"]

# Every ufunc of the generated table.
NAMES = sorted(
    n for n in dir(compiled)
    if isinstance(getattr(compiled, n), np.ufunc) and getattr(compiled, n).__name__ == n
)
UNARY = [n for n in NAMES if getattr(compiled, n).nin == 1]
BINARY = [n for n in NAMES if getattr(compiled, n).nin == 2]
OTHER = [n for n in NAMES if getattr(compiled, n).nin > 2]
# One ufunc for each resolver, and more of those with unusual rows.
UNARY_KINDS = ["negative", "sign", "_ones_like", "absolute", "isnat", "isfinite", "positive", "sin",
               "logical_not", "frexp", "modf", "rint", "square"]
BINARY_KINDS = ["add", "subtract", "multiply", "floor_divide", "divide", "remainder", "divmod",
                "equal", "less", "logical_and", "maximum", "ldexp", "power", "arctan2",
                "bitwise_and", "left_shift", "matmul", "float_power"]


def outs(name, *given):
    n = getattr(compiled, name).nout
    return [*given, *["-"] * (n - len(given))]


def sweep(t, castings, signatures, random):
    """Everything the two tables have in common."""
    for name in UNARY:
        for casting in castings if name not in UNARY_KINDS else CASTINGS:
            t.add(name, [ARRAYS, *outs(name)], casting)
    for name in BINARY:
        for casting in castings if name not in BINARY_KINDS else ["unsafe", *castings]:
            t.add(name, [MANY, MANY, *outs(name)], casting)
    for name in BINARY_KINDS:
        for casting in ["no", "equiv", "safe"]:
            t.add(name, [SOME, SOME, *outs(name)], casting)
    for name in UNARY_KINDS:
        for casting in ["safe", "same_kind", "unsafe"]:
            t.add(name, [SOME[:-3], SOME[:-3], *outs(name)[1:]], casting)
        t.add(name, [META, *outs(name)])
        t.add(name, [META, META, *outs(name)[1:]])
    for name in BINARY_KINDS:
        for casting in ["same_kind", "unsafe"]:
            t.add(name, [SMALL + ["m[s]", "M[D]"], ["f", "l", "m[ms]", "int", "float"],
                         SMALL + ["m[ms]", "M[D]"], *outs(name)[1:]], casting)
        t.add(name, [META, META, *outs(name)])
        t.add(name, ["d#", "f", META, *outs(name)[1:]])
    for name in signatures:
        ufunc = getattr(compiled, name)
        plain = ["?", "b", "l", "L", "f", "D", "m[s]", "O", *(["int", "float"] if ufunc.nin > 1 else [])]
        for casting in ["safe", "same_kind", "unsafe"]:
            for c in ["?", "b", "l", "q", "e", "f", "d", "D", "O", "m", "M"]:
                ins, out = ["-"] * ufunc.nin, ["-"] * ufunc.nout
                for sig in {
                    (*ins, *[c] * ufunc.nout): 0,
                    (*ins, c, *out[1:]): 0,
                    (c, *ins[1:], *out): 0,
                    (*ins[1:], c, *out): 0,
                    (*[c] * ufunc.nin, *out): 0,
                    (*[c] * ufunc.nargs,): 0,
                }:
                    t.add(name, [*[plain] * ufunc.nin, *out], casting, sig)
    for name in OTHER:
        for _ in range(random * 2):
            ops = rng.choice(MANY, getattr(compiled, name).nin)
            t.add(name, [*map(str, ops), *outs(name)], str(rng.choice(CASTINGS)))
        for _ in range(random * 2):
            ops = rng.choice(NUMBERS + list(WEAK), getattr(compiled, name).nin)
            t.add(name, [*map(str, ops), *outs(name)], str(rng.choice(CASTINGS)))
    for _ in range(random * 60):
        name = str(rng.choice(NAMES))
        ufunc = getattr(compiled, name)
        ops = [str(x) for x in rng.choice(MANY if ufunc.nin > 1 else ARRAYS, ufunc.nin)]
        ops += [str(x) for x in rng.choice(ARRAYS + ["-"] * 30, ufunc.nout)]
        sig = None
        if rng.random() < 0.5:
            sig = [str(x) for x in rng.choice(list("?blLfdDOmMSU") + ["-"] * 12, ufunc.nargs)]
            if set(sig) == {"-"}:
                sig = None
        t.add(name, ops, str(rng.choice(CASTINGS)), sig)


t = Table("type_resolvers", resolve)
sweep(t, ["same_kind"], UNARY_KINDS[:8] + BINARY_KINDS, 50)
# Long doubles are doubles in the port. Here this makes no difference, unlike in the
# combination with other complex numbers (`g + F` is `D` where `g` has 8 bytes).
LONG = [["g"], [c for c in NUMBERS if c not in "FD"] + ["g", "G", "m[s]", "int"]]
for name in ["add", "subtract", "multiply", "maximum", "equal", "logical_or"]:
    for casting in ["same_kind", "unsafe"]:
        t.add(name, [*LONG, "-"], casting)
        t.add(name, [*LONG[::-1], "-"], casting)
t.save()


t = Table("user_type_resolvers", resolve)
RATIONAL = ["r", "?", "b", "h", "i", "l", "q", "B", "L", "e", "f", "d", "D", "int", "float", "complex"]
R_BINARY = """add subtract multiply divide remainder floor_divide minimum maximum equal not_equal
    less greater less_equal greater_equal logical_and arctan2 power divmod ldexp""".split()
R_UNARY = """negative absolute floor ceil trunc rint square reciprocal sign sin isfinite isnat
    positive logical_not _ones_like modf""".split()
for casting in CASTINGS:
    for name in R_BINARY:
        n = compiled.__dict__[name].nout - 1
        t.add(name, [RATIONAL, RATIONAL, "-", *["-"] * n], casting)
        t.add(name, [["r", "l", "d", "int"], ["r", "l", "d", "float"], RATIONAL[:-3], *["-"] * n],
              casting)
        for sig in ["--r", "rr-", "r--", "-r-", "rrr", "--d", "rr?", "dd-", "l--", "d--", "O--"]:
            t.add(name, [RATIONAL, ["r", "i", "l", "d", "D", "int", "float"], "-", *["-"] * n],
                  casting, [*sig, *["-"] * n])
    for name in R_UNARY:
        n = compiled.__dict__[name].nout - 1
        t.add(name, [RATIONAL[:-3], ["-", *RATIONAL[:-3]], *["-"] * n], casting)
        for sig in ["-r", "r-", "rr", "-d", "d-", "?-"]:
            t.add(name, [RATIONAL[:-3], ["-", "r", "d"], *["-"] * n], casting, [*sig, *["-"] * n])
    # A loop with the user dtype as its output only: (int64, int64) -> rational
    t.add("test_add", [RATIONAL, RATIONAL, ["-", "r", "l", "d"]], casting)
    t.add("test_add_rationals", [RATIONAL, RATIONAL, ["-", "r", "l", "d"]], casting)
    t.add("test_add", [RATIONAL, RATIONAL, "-"], casting, "--r")
    triplets = ["{f0:L@0,f1:L@8,f2:L@16}24", "{f0:>L@0,f1:>L@8,f2:>L@16}24",
                "{f0:I@0,f1:I@4,f2:I@8}12", "{f0:i@0,f1:d@4}12", "V24", "l", "S5"]
    t.add("add_triplet", [triplets, triplets, ["-", *triplets]], casting)
    for sig in ["V--", "--V", "VVV", "l--"]:
        t.add("add_triplet", [triplets, triplets, "-"], casting, sig)
t.save()

# What the exceptions carry besides their text.
def details():
    cases = [
        ("add", "same_kind", ["M[s]", "M[s]", "-"], None),
        ("add", "same_kind", ["S5", "l", "-"], None),
        ("maximum", "same_kind", ["f", "l", "-"], ["-", "-", "l"]),
        ("negative", "safe", ["d", "f"], None),
        ("negative", "safe", [">i", "b"], ["b", "b"]),
        ("add", "safe", ["d", "D", "l"], None),
        ("add", "safe", ["d", "D", "-"], ["d", "d", "d"]),
        ("equal", "no", ["f", ">d", "-"], None),
        ("modf", "same_kind", ["d", "l", "-"], ["d", "d", "d"]),
        ("divmod", "same_kind", ["m[s]", "d", "-", "-"], None),
        ("divmod", "equiv", ["h", "i", "-", "b"], ["i", "i", "i", "i"]),
        ("divmod", "no", ["l", "l", "-", "d"], ["l", "l", "l", "l"]),
    ]
    for name, casting, ops, sig in cases:
        signature = sig and tuple(None if s == "-" else np.dtype(s) for s in sig)
        try:
            resolve(getattr(compiled, name), casting, [dtype(o) for o in ops], signature)
        except np._core._exceptions.UFuncTypeError as e:
            index = getattr(e, "in_i", getattr(e, "out_i", None))
            cast = [code(e.from_), code(e.to), e.casting, index] if index is not None else None
            dtypes = [code(d) for d in e.dtypes] if cast is None else None
            assert e.ufunc.__name__ == name
            yield {"u": name, "c": casting, "ops": ops, "s": sig,
                   "kind": type(e).__qualname__, "dtypes": dtypes, "cast": cast}
        # Other errors carry nothing.


golden.write_records("core", "ufunc_error_details", list(details()))

if __name__ == "__main__" and "--direct" not in sys.argv:
    def whole(ufunc, casting, operands, signature, **options):
        if signature is not None:
            options["signature"] = signature
        forget(ufunc)
        return ufunc.resolve_dtypes(tuple(operands), casting=casting, **options)

    t = Table("resolve_dtypes", whole)
    sweep(t, ["same_kind"], ["add", "equal", "ldexp", "divmod", "absolute"], 50)
    for name in BINARY:
        # NumPy crashes for the others.
        if compiled.__dict__[name].nout != 1 or not compiled.__dict__[name].types:
            continue
        for casting in CASTINGS if name in BINARY_KINDS else ["unsafe"]:
            t.add(name, ["-", ARRAYS, "-"], casting, reduction=True)
            t.add(name, [SOME[:-3], SOME[:-3], "-"], casting, reduction=True)
        for sig in ["l--", "d--", "O--", "?--", "-d-", "m--", "f?-"]:
            t.add(name, ["-", SMALL + ["m[s]", "M[s]"], "-"], "unsafe", sig, reduction=True)
    # Arguments that make no sense.
    for ops in ["d -", "d d", "d d d d", "- d -", "d - -", "- - -", "- d d", "d - d"]:
        t.add("add", ops.split())
        t.add("add", ops.split(), signature="dd-")
        t.add("add", ops.split(), reduction=True)
        t.add("add", ops.split(), signature="--d", reduction=True)
    for name, ops in [("divmod", "d d - -"), ("negative", "- d"), ("clip", "- d d -")]:
        t.add(name, ops.split(), reduction=True)
        t.add(name, ops.split(), signature="d", reduction=True)
    for ops in ["S0 S0 -", "U0 U3 -", "V0 V8 -", "S0 int -"]:
        for name in ["equal", "less", "add"]:
            t.add(name, ops.split())
    t.save()

    t = Table("random_resolve_dtypes", whole)
    rng = np.random.default_rng(77)

    def pick(options, p=None):
        return str(rng.choice(options, p=p))

    def time():
        c = pick(["m", "M"])
        if rng.random() > 0.12:
            n = int(rng.choice([1, 1, 1, 2, 3, 7, 10, 12, 60, 1000, 86400, 2**31 - 1,
                                rng.integers(1, 5000)]))
            c += f"[{'' if n == 1 else n}{pick('Y M W D h m s ms us ns ps fs as'.split())}]"
        return ">" * int(rng.random() < 0.15) + c

    SWAPPED = [">" + c for c in "hHiIlLqQefdFD"]
    FLEXIBLE = "S0 S1 S5 S300 U0 U1 U3 >U3 U99 V0 V1 V8 V16".split() + list(STRUCTS)

    def operand(plain):
        if plain and rng.random() < 0.18:
            return pick(list(WEAK))
        kind = pick(["number", "time", "flexible", "O"], [0.42, 0.33, 0.15, 0.1])
        text = {"number": lambda: pick(NUMBERS + SWAPPED), "time": time,
                "flexible": lambda: pick(FLEXIBLE), "O": lambda: "O"}[kind]()
        return text + "#" * int(rng.random() < 0.08 and text[0] != "{")

    # Without a length, the output stands for all of its class.
    for name, ops in [("positive", ["l"]), ("add", ["d", "O"])]:
        for casting in CASTINGS:
            t.add(name, [*ops, ["V0", "S0", "U0", "M", "m"]], casting, "O" * len(ops) + "O")
    for _ in range(20000):
        name = pick(UNARY_KINDS + BINARY_KINDS if rng.random() < 0.8 else NAMES)
        ufunc = getattr(compiled, name)
        ops = [operand(ufunc.nin > 1) for _ in range(ufunc.nin)]
        if ufunc.nin > 1 and rng.random() < 0.25:  # operands that have to do with each other
            ops[-1] = time() if ops[0].strip(">")[0] in "mM" else ops[0]
        sig = None
        if rng.random() < 0.5:
            known = [t for t in ufunc.types if not set("gG") & set(t)]
            if known and rng.random() < 0.4:
                sig = [c if rng.random() < 0.7 else "-" for c in pick(known).replace("->", "")]
            else:
                sig = [pick(list("?bBhilLqQefdDFOmMSUV")) if rng.random() < 0.4 else "-"
                       for _ in range(ufunc.nargs)]
        options = {}
        if name in BINARY and ufunc.nout == 1 and ufunc.types and rng.random() < 0.2:
            options["reduction"] = True
            ops = ["d" if o in WEAK else o for o in ops]
            ops = [ops[0] if rng.random() < 0.5 else "-", ops[1], "-"]
            sig = sig and [*sig[:2], "-"]
        else:
            ops += [operand(False) if rng.random() < 0.3 else "-" for _ in range(ufunc.nout)]
        if sig and set(sig) == {"-"}:
            sig = None
        casting = pick(["no", "equiv", "safe", "same_kind", "unsafe"], [0.1, 0.1, 0.2, 0.3, 0.3])
        t.add(name, ops, casting, sig, **options)
    t.save()
