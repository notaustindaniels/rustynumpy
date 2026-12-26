"""Random calls of NumPy as text, made from the signatures of its functions.

Every case is a dictionary: `name` (what it is about), `vars` (names and expressions of the arrays it
uses) and `code` (an expression, or a statement). The text depends on the seed alone.
"""

import inspect
import random

import numpy as np
from numpy.lib import recfunctions

NUMBERS = "? b B h H i I q Q e f d F D".split()
COMMON = ["d", "d", "d", "f", "q", "q", "i", "?", "D"]
OTHERS = ["O", "S3", "U3", "M8[D]", "M8[s]", "M8", "m8[h]", "m8[s]", "V4", "i4,f8", "T", "(2,)i2",
          "{'names': ['a', 'b'], 'formats': ['i2', 'S2'], 'offsets': [0, 4]}"]
LAYOUTS = ["", "", "", "", "F", "r", "s", "u", "b", "c", "w", "x", "Fr", "sr", "bu", "i", "m", "M"]
LITERALS = ["0", "1", "2", "-1", "3", "2.5", "-0.5", "0.0", "1e300", "float('nan')", "float('inf')", "1j", "True", "False",
            "[1, 2, 3]", "[1.5, 2]", "[[1, 2], [3, 4]]", "[]", "[[]]", "(1, 2)", "[True, False]", "np.float32(1.5)",
            "np.int8(3)", "np.uint8(200)", "np.float64(2)", "np.bool(True)", "np.int64(-7)", "np.complex64(1 + 2j)",
            "np.str_('ab')", "np.datetime64('2020-02-29')", "np.timedelta64(3, 'h')", "2**70", "10**400",
            "'abc'", "'12'", "b'x'", "None", "Fraction(1, 2)", "range(3)", "300", "-129", "np.array(3)", "np.array(2.5)"]

# Other ways to say it, functions that print, read, write or change settings, and results that nobody promises.
SKIP = set("""
    test show_config show_runtime info save savez savez_compressed load loadtxt savetxt genfromtxt fromfile fromregex memmap
    set_printoptions get_printoptions printoptions setbufsize getbufsize seterr geterr seterrcall geterrcall errstate
    empty empty_like get_include may_share_memory shares_memory source who lookfor deprecate deprecate_with_doc asmatrix
    mafromtxt fromflex set_string_function nested_iters mask_cols getdata add_newdoc add_docstring bmat typename
    outer_indices rec_join join_by stack_arrays ndenumerate ndindex ids
""".split())

SHAPES = [(), (0,), (1,), (2,), (3,), (4,), (5,), (3,), (4,), (17,), (40,), (2, 3), (3, 3), (3, 4), (4, 1), (1, 3), (0, 3), (2, 2),
          (3, 3), (2, 3, 4), (3, 1, 2), (1, 1, 1), (2, 2, 2), (2, 1, 3, 2)]


def signatures(space, module, names):
    """[(text, name, parameters)] for the functions of a module."""
    out = []
    for name in sorted(set(names)):
        function = getattr(module, name, None)
        if name.startswith("_") or name in SKIP or isinstance(function, (type, np.ufunc)) or not callable(function):
            continue
        try:
            out.append((f"{space}.{name}", name, list(inspect.signature(function).parameters.values())))
        except (TypeError, ValueError):
            pass
    return out


FUNCTIONS = (
    signatures("np", np, np.__all__) + signatures("np.linalg", np.linalg, np.linalg.__all__) + signatures("np.fft", np.fft, np.fft.__all__)
    + signatures("np.strings", np.strings, np.strings.__all__) + signatures("stride_tricks", np.lib.stride_tricks, ["as_strided", "sliding_window_view"])
    + signatures("rfn", recfunctions, recfunctions.__all__)
    + signatures("np.polynomial.polynomial", np.polynomial.polynomial, np.polynomial.polynomial.__all__)
)
MASKED = signatures("np.ma", np.ma, np.ma.__all__)
UFUNCS = sorted({n for n in dir(np) if isinstance(getattr(np, n), np.ufunc)} - {"frompyfunc"})
STRING_UFUNCS = sorted(n for n in dir(np.strings) if isinstance(getattr(np.strings, n), np.ufunc))
METHODS = [(name, name, list(inspect.signature(getattr(np.ndarray, name)).parameters.values())[1:]) for name in dir(np.ndarray)
           if not name.startswith("_") and name not in ("tofile", "dump", "ctypes", "to_device", "T", "base", "data", "device", "dtype", "flags", "flat",
                                                        "imag", "itemsize", "mT", "nbytes", "ndim", "real", "shape", "size", "strides")]
ATTRIBUTES = "T base device dtype flat imag itemsize mT nbytes ndim real shape size strides".split()
OPERATORS = "+ - * / // % ** @ == != < <= > >= & | ^ << >>".split()
COMPARISONS = "== != < <= > >=".split()

ARRAYS = set("""a x x1 x2 b y v arr m ar1 ar2 a1 a2 ary A array element test_elements object val data z c c1 c2 w weights fp xp xi values value
    sample p r ar prototype src dst f output to_begin to_end prepend append off aweights fweights u arg1 arg2 target X input base r1 r2 pts
    roots source destination cov mean obj seq old new chars sub""".split())
LISTS = set("arrays tup arys operands keys condlist choicelist seqarrays".split())
FLAGS = set("""subok keepdims endpoint returned overwrite_input assume_unique invert full unpack hermitian compute_uv full_matrices return_index
    return_inverse return_counts sorted equal_nan retstep rowvar bias density sparse increasing strict suppress_small unique trim pad_left right
    include_initial stable descending correction usemask asrecarray shrink hardmask keep_mask hard_mask copy fractional sign flatten writeable
    recurse align drop_names zero_unassigned masked_equal allow_masked endwith propagate_mask tensor scl compressed keepends""".split())
INTEGERS = set("""k n N M num offset ddof ndmin ndmax minlength deg precision ndim start stop step end count width roll maxsplit tabsize m1 decimals
    edge_order size itemsize start_or_stop min_digits pad_right exp_digits lbnd pow maxpower i dims""".split())
WORDS = {
    "order": ["C", "F", "A", "K", "C", "F", "Z"], "casting": ["no", "equiv", "safe", "same_kind", "unsafe", "same_kind", "unsafe", "wrong"],
    "kind": ["quicksort", "mergesort", "heapsort", "stable", "introselect", "bad"], "side": ["left", "right", "L", "middle"], "device": ["cpu", "gpu"],
    "norm": ["backward", "ortho", "forward", "bad"], "indexing": ["ij", "xy"], "UPLO": ["L", "U", "l", "X"], "bitorder": ["big", "little", "no"],
    "method": ["linear", "lower", "higher", "midpoint", "nearest", "median_unbiased", "hazen", "weibull", "inverted_cdf", "bad"], "unit": ["D", "s", "auto"],
    "floatmode": ["fixed", "unique", "maxprec", "maxprec_equal"], "encoding": ["ascii", "utf8", "latin1"], "errors": ["strict", "ignore", "replace"],
    "sep": ["", " ", "a", ","], "fillchar": [" ", "*", "ab"], "weekmask": ["1111100", "Mon Tue", "0000000"], "separator": [", ", " "],
    "delimiter": [",", None], "deletechars": ["a"], "formatter": [None], "timezone": ["naive", "UTC"], "requirements": ["C", "F", "OWNDATA", "W"],
}


class Cases:
    def __init__(self, seed):
        self.r = random.Random(seed)
        self.vars = {}
        self.last = ()
        self.preferred = None

    # Small pieces

    def chance(self, p):
        return self.r.random() < p

    def one(self, options):
        return self.r.choice(options)

    def dtype(self):
        x = self.r.random()
        return self.one(COMMON) if x < 0.55 else self.one(NUMBERS) if x < 0.85 else self.one(OTHERS)

    def shape(self):
        """Often the shape of the previous array, or one that fits it."""
        x, last = self.r.random(), self.last
        if x < 0.45 and self.vars:
            return last
        if x < 0.7 and last:
            fit = [d if self.chance(0.7) else 1 for d in last]
            return tuple(fit[self.r.randrange(len(fit)):]) if self.chance(0.4) else tuple(fit)
        return self.one(SHAPES)

    def make(self, dtype=None, shape=None, layout=None):
        """The text of an expression for a new array."""
        dtype = self.dtype() if dtype is None else dtype
        shape = self.shape() if shape is None else shape
        layout = self.one(LAYOUTS) if layout is None else layout
        self.last = shape
        return f"mk({dtype!r}, {shape}, {self.r.randrange(1000)}" + (f", {layout!r})" if layout else ")")

    def bind(self, text):
        name = "abcdefgh"[len(self.vars) % 8]
        self.vars[name] = text
        return name

    def array(self, dtype=None, shape=None, layout=None):
        """An array argument: mostly a new variable, sometimes a view of an old one, or something else."""
        if self.preferred and self.chance(0.6):
            return self.preferred
        x = self.r.random()
        if self.vars and x < 0.08:
            old = self.one(sorted(self.vars))
            return self.one([old, old, f"{old}[::-1]", f"{old}.T", f"{old}[1:]", f"{old}[...]"])
        if dtype is None and shape is None and x < 0.2:
            return self.one(LITERALS)
        if x < 0.22:
            return f"Duck({self.bind(self.make(dtype, shape, layout))})"
        if x < 0.225:
            return "Defers()"
        name = self.bind(self.make(dtype, shape, layout))
        return f"{name}.tolist()" if self.chance(0.05) else name

    def integer(self):
        return self.one(["0", "1", "2", "3", "-1", "-2", "5", "1", "2", "3", "np.int64(2)", "2.0", "None", "True", "10", "'a'", "np.array(1)", "2**62"])

    def axis(self):
        return self.one(["0", "0", "1", "-1", "-1", "None", "2", "-2", "(0, 1)", "(0,)", "()", "(-1, 0)", "(0, 0)", "5", "np.int64(0)", "1.0", "'x'"])

    def dtype_text(self):
        names = [repr(t) for t in ["f4", "f8", "i4", "i8", "?", "c8", "O", "S", "U5", "u1", "f2", ">f8", "M8[s]", "m8", "i4,f8", "T", "nonsense"]]
        return self.one(names + ["float", "int", "bool", "complex", "object", "str", "np.float32", "np.int16", "np.dtype('f8')", "None", "np.floating"])

    def shape_text(self):
        return self.one(["(2, 3)", "(3,)", "()", "4", "(0, 2)", "-1", "(-1, 2)", "[2, 2]", "(1, 3, 2)", "(6,)", "(2, -1)", "None", "(2.0, 3)", "np.array([1, 2])"])

    def indices(self, dtype="q"):
        """Small integers, mostly inside of arrays."""
        if self.chance(0.4):
            return self.one(["0", "[0, 1]", "[0, 0, 1]", "[]", "-1", "[[0, 1], [1, 0]]", "[2, -1]", "np.array([0, 1])", "np.array([1, 0], 'u1')", "[5]",
                             "np.array(1)", "slice(1)", "slice(None, None, 2)", "[True, False, True]", "np.array([0, -1])[::-1]", "1.0", "[0.0]"])
        return f"{self.bind(self.make(dtype, layout=''))} % 3"

    def index(self):
        """What stands between the brackets."""
        def item():
            return self.one(["0", "1", "-1", "...", ":", "None", "1:", "::-1", "::2", ":0", "-2:", "2:1", "[0, 1]", "[0, -1, 1]", "[]", "[[0], [1]]", "True", "False",
                             "np.array([0, 1])", "np.array([True, False, True])", "np.int64(1)", "np.array(0)", "7", "3:0:-2", "np.array([], 'i8')", "slice(None)",
                             "[True, False]", "np.array([[0, 1], [1, 1]])", "1.5", "'a'", "'f0'", "['f0']", "np.newaxis", "np.array([1, 0], 'u1')", "(0, 1)"])
        x = self.r.random()
        if x < 0.12 and self.vars:
            name = sorted(self.vars)[0]
            return self.one([f"{name} > 0", f"{name} == {name}", f"np.nonzero({name})", f"np.argsort({name}, axis=0)", f"~({name} > 1)"])
        if x < 0.45:
            return item()
        return ", ".join(item() for _ in range(self.r.choice([2, 2, 2, 3, 3, 4]))) + ("," if self.chance(0.02) else "")

    def references(self, name):
        """Whether the memory of an array holds addresses."""
        return any(f"mk('{kind}'" in self.vars.get(name, "") for kind in "OT")

    # Arguments by the name of the parameter

    def argument(self, name, function=""):
        if name in ("k", "n") and function in ("tri", "eye", "ones", "identity") and self.chance(0.5):
            return self.one(["2", "3", "4"])
        if name in ("axis", "axis1", "axis2", "axisa", "axisb", "axisc"):
            return self.axis()
        if name == "axes":
            return self.one(["(1, 0)", "(0, 1)", "None", "1", "2", "0", "([0], [1])", "(0, 2, 1)", "(-1, -2)", "[0]", "(0, 0)"])
        if name in ("dtype", "ndtype", "type1", "type2", "from_", "to", "required_dtype", "arrays_and_dtypes"):
            return self.dtype_text() if self.chance(0.8) else self.array()
        if name in ("shape", "newshape", "new_shape", "dimensions", "window_shape"):
            return self.shape_text()
        if name == "s" and function.endswith(("n", "2")):
            return self.one(["(3, 3)", "None", "(2, 5)", "(4,)", "(-1, 2)"])
        if name in ("out",):
            old = sorted(self.vars)
            return self.one(["None", self.one(old) if old else "None", self.bind(self.make()), self.bind(self.make(layout=""))])
        if name in ("where", "condition", "mask", "filt", "ignoremask") or name == "cond":
            return self.one(["True", "False", "[True, False, True]"]) if self.chance(0.3) else self.bind(self.make("?"))
        if name in ("indices", "ind", "kth", "multi_index", "sorter", "choices", "index"):
            return self.indices()
        if name in ("repeats", "reps", "shift", "indices_or_sections", "offsets", "pad_width"):
            return self.one(["1", "2", "0", "3", "(1, 2)", "[1, 0, 2]", "[1, 2]", "-1", "np.array([0, 2])", "((1, 0), (0, 1))"])
        if name in ("bins",):
            return self.one(["3", "10", "[0, 1, 2, 5]", "'auto'", "np.linspace(-3, 3, 4)", "'sturges'", "0", "[2, 1]", "'fd'"])
        if name in ("range",):
            return self.one(["None", "(0, 5)", "(-1.5, 2)", "(3, 1)", "[(0, 1), (0, 2)]"])
        if name in ("q",):
            return self.one(["50", "0.5", "[0.25, 0.75]", "[10, 90]", "1", "0", "-1", "101", "np.array([[0.1], [0.2]])", "float('nan')"])
        if name in ("initial", "fill_value", "constant_values", "nan", "posinf", "neginf", "default", "fill"):
            return self.one(["0", "1", "2.5", "-1", "None", "float('nan')", "np.float32(3)", "1j", "'a'", "10**20", "True", "[1, 2]", "np._NoValue"])
        if name in ("a_min", "a_max", "min", "max"):
            return self.one(["0", "1", "-1", "2.5", "None", "np._NoValue", "3"]) if self.chance(0.7) else self.array()
        if name in ("rtol", "atol", "tol", "rcond", "beta", "dx", "discont", "period", "threshold", "cond"):
            return self.one(["0", "1e-3", "0.5", "None", "2", "float('nan')", "1", "np._NoValue"])
        if name in ("func", "func1d", "function"):
            return self.one(["np.sum", "np.sort", "lambda v: v[0]", "lambda v: v * 2", "np.max", "lambda *v: v[0] + 1", "len", "np.cumsum"])
        if name == "mode":
            if function in ("take", "choose", "put", "ravel_multi_index", "array"):
                return self.one(["'raise'", "'wrap'", "'clip'", "'other'"])
            if function == "qr":
                return self.one(["'reduced'", "'complete'", "'r'", "'raw'", "'x'"])
            return self.one(["'valid'", "'same'", "'full'", "'constant'", "'edge'", "'reflect'", "'wrap'", "'mean'"])
        if name == "ord":
            return self.one(["None", "1", "2", "-1", "-2", "'fro'", "'nuc'", "np.inf", "-np.inf", "0", "3", "'x'"])
        if name == "bins" or name == "like":
            return self.one(["None", "None", "np.ones(2)", "Defers()"])
        if name in ("usecols", "names", "key", "converters", "defaults", "namemapper", "legacy", "fmt", "optimize", "period", "to_end"):
            return self.one(["None", "'a'", "['a']", "'f0'", "('f0', 'f1')", "{}", "False"])
        if name in ("start", "stop") and function in ("linspace", "arange", "logspace", "geomspace"):
            return self.one(["0", "1", "2", "10", "-3", "0.5", "2.5", "1j", "np.float32(3)", "1e-3", "float('nan')", "[1, 2]", "np.arange(3)", "'a'"])
        if name == "num":
            return self.one(["5", "2", "1", "0", "7", "3", "-1", "2.0", "np.int8(4)"])
        if name in WORDS:
            return repr(self.one([*WORDS[name], WORDS[name][0]]))
        if name in FLAGS:
            return self.one(["True", "False", "True", "False", "None", "1"]) if self.chance(0.9) else "np._NoValue"
        if name in LISTS:
            return self.arrays()
        if name in INTEGERS:
            return self.integer()
        if name in ARRAYS:
            return self.array()
        return self.one(["None", "1", "'abc'", "True", "2.5"]) if self.chance(0.4) else self.array()

    def arrays(self):
        """A list of arrays that often fit together."""
        dtype, shape = self.dtype(), self.shape()
        items = [self.array(dtype if self.chance(0.7) else None, shape if self.chance(0.85) else None) for _ in range(self.one([1, 2, 2, 2, 3, 3]))]
        x = self.r.random()
        return f"[{', '.join(items)}]" if x < 0.6 else f"({', '.join(items)},)" if x < 0.95 else items[0]

    def call(self, text, name, parameters):
        """A call with all required arguments and some of the others."""
        args, kwargs, optional = [], [], sum(p.default is not p.empty for p in parameters)
        often = 0.35 if optional < 4 else 0.2
        for p in parameters:
            if p.kind is p.VAR_POSITIONAL:
                if name in ("reshape", "transpose", "resize", "item") and self.chance(0.7):
                    args += [self.one(["0", "1", "2", "-1", "3"]) for _ in range(self.r.randrange(4))]
                else:
                    args += [self.argument(p.name if p.name in ARRAYS else "a", name) for _ in range(self.r.randrange(4))]
            elif p.kind is p.VAR_KEYWORD:
                continue
            elif p.default is p.empty:
                value = self.argument(p.name, name)
                if p.kind is p.KEYWORD_ONLY or (p.kind is p.POSITIONAL_OR_KEYWORD and (kwargs or self.chance(0.08))):
                    kwargs.append(f"{p.name}={value}")
                elif not kwargs:
                    args.append(value)
            elif self.chance(often):
                kwargs.append(f"{p.name}={self.argument(p.name, name)}")
        if self.chance(0.01):
            args.append("1")
        if self.chance(0.01):
            kwargs.append("nonsense=1")
        return f"{text}({', '.join(args + kwargs)})"

    # Kinds of cases: each returns (name, code)

    def function(self):
        text, name, parameters = self.one(FUNCTIONS)
        special = getattr(self, f"call_{name}", None)
        if special and (name == "as_strided" or self.chance(0.8)):  # other strides leave the memory
            return name, special(text)
        return name, self.call(text, name, parameters)

    def masked(self):
        text, name, parameters = self.one(MASKED)
        if name == "frombuffer":
            return f"ma.{name}", self.call_frombuffer(text)
        if self.chance(0.6):
            self.preferred = self.bind(self.make(self.one(COMMON), layout="M"))
        return f"ma.{name}", self.call(text, name, parameters)

    def method(self):
        a = self.bind(self.make())
        if self.chance(0.1):
            name = self.one([n for n in ATTRIBUTES if n != "base"])
            return name, f"{a}.{name}"
        _, name, parameters = self.one([m for m in METHODS if m[0] != "tobytes"] if self.references(a) else METHODS)
        special = getattr(self, f"method_{name}", None)
        if special and (name == "dumps" or self.chance(0.8)):
            return name, special(a)
        return name, self.call(f"{a}.{name}", name, parameters)

    def keywords(self, names, chance=0.2):
        return "".join(f", {n}={self.argument(n)}" for n in names if self.chance(chance))

    def ufunc(self):
        strings = self.chance(0.08)
        name = self.one(STRING_UFUNCS if strings else UFUNCS)
        function = getattr(np.strings if strings else np, name)
        space = "np.strings" if strings else "np"
        args = [self.array(self.one(["U3", "S3", "T"]) if strings and self.chance(0.8) else None) for _ in range(function.nin)]
        if function.nout > 1 and self.chance(0.2):
            kw = f", out=({', '.join(self.one(['None', self.bind(self.make())]) for _ in range(function.nout))})"
        else:
            kw = self.keywords(["out"], 0.2)
        kw += self.keywords(["where"], 0.12) + self.keywords(["dtype", "casting", "order", "subok"], 0.08)
        if function.signature and self.chance(0.3):
            kw += self.keywords(["axis", "axes", "keepdims"], 0.4)
        return name, f"{space}.{name}({', '.join(args)}{kw})"

    def ufunc_method(self):
        name = self.one([n for n in UFUNCS if getattr(np, n).nin == 2] if self.chance(0.9) else UFUNCS)
        method = self.one(["reduce", "reduce", "reduce", "accumulate", "reduceat", "outer", "at"])
        a = self.array()
        text = f"np.{name}.{method}"
        if method == "reduce":
            return f"{name}.reduce", f"{text}({a}{self.keywords(['axis', 'dtype', 'out', 'keepdims', 'initial', 'where'], 0.25)})"
        if method == "accumulate":
            return f"{name}.accumulate", f"{text}({a}{self.keywords(['axis', 'dtype', 'out'], 0.25)})"
        if method == "reduceat":
            return f"{name}.reduceat", f"{text}({a}, {self.indices()}{self.keywords(['axis', 'dtype', 'out'], 0.25)})"
        if method == "outer":
            return f"{name}.outer", f"{text}({a}, {self.array()}{self.keywords(['dtype', 'out', 'where'], 0.1)})"
        return f"{name}.at", f"{text}({self.bind(self.make())}, {self.indices()}" + (f", {self.array()})" if getattr(np, name).nin == 2 else ")")

    def operator(self):
        a, op = self.array(), self.one(OPERATORS)
        x = self.r.random()
        if x < 0.08:
            unary = self.one(["-", "+", "~", "abs", "bool", "int", "float", "complex", "len", "hash", "list", "str", "repr", "round", "iter", "operator.index", "bytes"])
            if unary == "bytes" and self.references(a) or unary == "hash":
                unary = "len"
            return unary, f"{unary}({a})"
        b = self.array()
        if x < 0.25 and op not in COMPARISONS:
            target = self.bind(self.make())
            return f"{op}=", f"{target} {op}= {b}"
        if x < 0.3:
            return "divmod", f"divmod({a}, {b})"
        if x < 0.35:
            return "pow", f"pow({a}, {b}, {self.one(['None', '3'])})"
        return op, f"{a} {op} {b}"

    def scalars(self):
        """Arithmetic and methods of scalars."""
        def scalar():
            if self.chance(0.3):
                return self.one(["1", "2.5", "-3", "0", "1j", "True", "2**40", "10**30", "float('nan')", "None", "'a'", "Fraction(1, 2)"])
            return f"{self.bind(self.make(self.dtype(), (), ''))}[()]"
        x = self.r.random()
        a = f"{self.bind(self.make(self.dtype(), (), ''))}[()]"
        if x < 0.65:
            op = self.one(OPERATORS[:7] + OPERATORS[8:])
            pair = (a, scalar()) if self.chance(0.7) else (scalar(), a)
            return f"scalar {op}", f"{pair[0]} {op} {pair[1]}"
        if x < 0.8:
            f = self.one(["int", "float", "complex", "bool", "str", "repr", "hash", "-", "abs", "~", "round", "np.array", "np.dtype", "list", "len", "bytes", "format"])
            # The hash of a NaN is that of the object.
            return f"scalar {f}", f"hash({a}) if {a} == {a} else None" if f == "hash" else f"{f}({a})"
        if x < 0.9:
            spec = self.one([".3f", "10", "d", "e", "g", "x", "", ">8", "s", "05d", "%", ".2e"])
            return "scalar format", f"format({a}, {spec!r})"
        name = self.one(["item()", "tolist()", "astype('f4')", "dtype", "shape", "real", "imag", "T", "ndim", "size", "itemsize", "conjugate()", "sum()", "round(1)", "is_integer()",
                         "as_integer_ratio()", "bit_count()", "hex()", "reshape(1)", "max()", "view('i4')", "byteswap()", "tobytes()", "__array__()", "__reduce__()", "base", "flags"])
        return f"scalar {name}", f"({a}).{name}"

    def getitem(self):
        a = self.bind(self.make())
        return "getitem", f"{a}[{self.index()}]"

    def setitem(self):
        a = self.bind(self.make())
        i = self.index()
        if self.chance(0.15):
            return "setitem op", f"{a}[{i}] {self.one(OPERATORS[:7])}= {self.array()}"
        return "setitem", f"{a}[{i}] = {self.array()}"

    def printing(self):
        a = self.array()
        x = self.r.random()
        if x < 0.35:
            return "repr", f"{self.one(['repr', 'str'])}({a})"
        if x < 0.5:
            return "format", f"format({a}, {self.one(['', '.3f', 'd', '>10', 's'])!r})"
        kw = "".join(f", {n}={self.one(v)}" for n, v in {
            "precision": ["2", "0", "8", "None"], "suppress_small": ["True", "False"], "max_line_width": ["20", "40", "None"], "separator": ["', '", "'|'"], "prefix": ["'ab'"],
            "suffix": ["')'"], "threshold": ["5", "0", "100"], "edgeitems": ["1", "2"], "floatmode": ["'fixed'", "'unique'", "'maxprec'", "'maxprec_equal'"], "sign": ["'+'", "' '", "'-'"],
            "legacy": ["'1.13'", "'1.21'", "'1.25'", "'2.1'", "False"], "formatter": ["{'float': lambda x: 'F'}", "{'all': str}"]}.items() if self.chance(0.2))
        return "array2string", f"np.array2string({a}{kw})"

    def dtypes(self):
        spec = [repr(t) for t in ["f8", ">i4", "i4,f8", "S5", "U", "V7", "(2,3)f4", "M8[ns]", "m8[25s]", "O", "a3", "T", "b1", "i4,(2,)f8,S2", "3i2", "", "x", "f4, f4", "=f2", "|b1", "<M8[Y]", "q", "D"]] + [
            "[('a', 'i4'), ('b', 'f8')]", "[('a', 'i4'), ('b', [('c', 'S2'), ('d', 'f4', (2,))])]", "[(('title', 'a'), 'i4'), ('b', 'O')]", "('i4', (2,))", "('V8', [('a', 'i4')])",
            "{'names': ['x', 'y'], 'formats': ['i1', 'f8']}", "{'names': ['x', 'y'], 'formats': ['i1', 'f8'], 'offsets': [1, 8], 'itemsize': 20}", "{'names': ['x'], 'formats': ['i1'], 'aligned': True}",
            "int", "float", "bool", "object", "None", "np.float32", "np.int64(3)", "np.dtypes.Int16DType", "np.dtypes.StringDType(na_object=None)", "[]", "[('', 'i4'), ('', 'i4')]", "[('a', 'i4'), ('a', 'f4')]",
            "np.dtype([('p', 'i1'), ('q', 'f8')], align=True)", "np.record", "(np.record, [('a', 'i4')])", "('f4', {})"]
        a, b = f"np.dtype({self.one(spec)})", f"np.dtype({self.one(spec)})"
        code = self.one([
            f"{a}", f"{a}", f"str({a})", f"{a} == {b}", f"{a} < {b}", f"{a} >= {b}", f"np.promote_types({a}, {b})", f"np.can_cast({a}, {b}, {self.one(WORDS['casting'])!r})", f"np.result_type({a}, {b})",
            f"np.result_type({a}, {self.one(LITERALS)})", f"{a}.descr", f"{a}.fields", f"{a}.names", f"{a}.isnative, {a}.flags, {a}.alignment, {a}.hasobject, {a}.isalignedstruct", f"{a}.base, {a}.shape, {a}.subdtype, {a}.ndim",
            f"{a}.name, {a}.str, {a}.char, {a}.kind, {a}.num, {a}.type, {a}.isbuiltin", f"{a}.newbyteorder({self.one(['', 'S', '>', 'x'])!r})", f"{a}[{self.one(['0', repr('a'), '-1', '[0]', repr('x'), '[' + repr('a') + ']'])}]",
            f"len({a})", f"hash({a}) == hash({b})", f"{a}.__reduce__()", f"{a} * 2", f"np.zeros(2, {a})", f"np.array(1, {a})", f"np.common_type(np.zeros(1, {a}))", f"np.min_scalar_type({self.one(LITERALS)})", f"np.issubdtype({a}, {b})",
            f"np.lib.format.dtype_to_descr({a})", f"bool({a})", f"np.finfo({a})", f"np.iinfo({a}).max", f"{a}.metadata", f"np.isdtype({a}, {self.one(['numeric', 'bool', 'real floating', 'integral', 'x'])!r})"])
        return "dtype", code

    def creation(self):
        """np.array and its relatives on nested lists."""
        def nested(depth):
            if depth == 0:
                return self.one(LITERALS[:14] + ["7", "-2", "0.25", "'x'", "b'yz'", "np.float32(2)", "np.array([1, 2])", "None", "2 + 1j", "10**20", "2**63", "datetime.date(2020, 1, 2)", "np.ones(2)", "'10'"][self.r.randrange(2):])
            size = self.one([1, 2, 2, 3, 0])
            plain = self.one(["1", "2.5", "'ab'", "True", "3"]) if self.chance(0.6) else None
            return "[" + ", ".join(plain if plain and depth == 1 else nested(depth - 1 if self.chance(0.97) else 0) for _ in range(size)) + "]"
        name = self.one(["array", "array", "asarray", "asanyarray", "ascontiguousarray", "asfortranarray", "asarray_chkfinite"])
        kw = self.keywords(["dtype"], 0.5) + (self.keywords(["copy", "order"], 0.15) if name in ("array", "asarray", "asanyarray") else "") + (self.keywords(["ndmin", "subok", "ndmax"], 0.12) if name == "array" else "")
        return name, f"np.{name}({nested(self.one([0, 1, 1, 2, 2, 3]))}{kw})"

    def conversion(self):
        a = self.bind(self.make())
        kw = self.keywords(["casting", "copy", "order", "subok"], 0.15)
        return "astype", f"{a}.astype({self.dtype_text()}{kw})"

    def random_numbers(self):
        number = lambda: self.one(["0.5", "1", "2.5", "10", "0", "-1", "100", "1e-3", "float('nan')", "[1, 2, 3]", "np.array([0.5, 2.0])", "0.25", "3", "1e8"])  # noqa: E731
        size = self.one(["", "", "3", "(2, 3)", "5", "()", "0", "None", "-1"])
        size = f"size={size}" if size else ""
        two = {"beta", "f", "gamma", "gumbel", "laplace", "logistic", "lognormal", "noncentral_chisquare", "normal", "uniform", "vonmises", "wald", "binomial", "negative_binomial"}
        one = {"chisquare", "exponential", "geometric", "logseries", "pareto", "poisson", "power", "rayleigh", "standard_gamma", "standard_t", "weibull", "zipf"}
        name = self.one(sorted(two | one) + ["integers", "integers", "random", "standard_normal", "choice", "permutation", "shuffle", "permuted", "triangular", "hypergeometric", "noncentral_f",
                                             "multinomial", "dirichlet", "multivariate_normal", "bytes", "standard_cauchy", "standard_exponential", "multivariate_hypergeometric"])
        new = self.chance(0.6)
        seed = self.r.randrange(100)
        g = self.one([f"np.random.default_rng({seed})", f"np.random.Generator(np.random.{self.one(['MT19937', 'PCG64', 'PCG64DXSM', 'Philox', 'SFC64'])}({seed}))"]) if new else f"np.random.RandomState({seed})"
        if name in two or name in one:
            args = [number() for _ in range(2 if name in two else 1)]
        elif name == "integers":
            name = name if new else "randint"
            args = [self.one(["10", "2**40", "-3", "0", "[3, 5]", "256", "2**64 - 1"])] + self.one([[], [], [self.one(["20", "2**63", "300", "[7, 9]"])]])
            args += [f"dtype={self.one(['np.int8', 'np.uint64', 'int', 'bool', 'np.uint32', repr('i2'), 'float'])}"] if self.chance(0.4) else []
            args += ["endpoint=True"] if new and self.chance(0.2) else []
        elif name in ("triangular", "hypergeometric", "noncentral_f"):
            args = [number() for _ in range(3)]
        elif name in ("choice", "permutation", "shuffle", "permuted"):
            args = [self.array() if self.chance(0.6) else self.one(["5", "10", "0", "[1, 2, 3]", "1"])]
            args += ["replace=False"] if name == "choice" and self.chance(0.4) else []
            args += [f"axis={self.one(['0', '1', '-1', '2'])}"] if new and self.chance(0.3) else []
            size = size if name == "choice" else ""
        elif name in ("multinomial", "multivariate_hypergeometric"):
            args = [self.one(["10", "[3, 4]", "0"]), self.one(["[0.2, 0.3, 0.5]", "[0.5, 0.6]", "[1.0]"])] if name == "multinomial" else ["[5, 3, 7]", self.one(["4", "0", "20"])]
        elif name == "dirichlet":
            args = [self.one(["[1, 2, 3]", "[0.1, 0.1]", "[-1, 1]"])]
        elif name == "multivariate_normal":
            args = ["[0, 1]", self.one(["[[1, 0.5], [0.5, 2]]", "[[1, 2], [2, 1]]", "np.eye(2)"])]
        elif name == "bytes":
            args, size = [self.one(["3", "0", "10"])], ""
        else:
            args = [f"dtype={self.one(['np.float32', 'np.float64', 'int'])}"] if new and name != "standard_cauchy" and self.chance(0.3) else []
        return f"random.{name}", f"{g}.{name}({', '.join(args + [size] * bool(size))})"

    # Calls that need arguments which fit together

    def numbers(self):
        return self.one([t for t in NUMBERS if t != "?"])

    def call_einsum(self, text):
        subscripts, count = self.one([("ij,jk->ik", 2), ("ij,jk", 2), ("ii", 1), ("ii->i", 1), ("ij->ji", 1), ("ij->", 1), ("ji", 1), ("i,i", 2), ("i,j", 2), ("i,i->i", 2), ("ij,j", 2), ("...j,...j", 2), ("...ij->...ji", 1),
                                      ("ijk,ijl->kl", 2), ("ij,ij->i", 2), ("ij,jk,kl->il", 3), ("...,...", 2), ("i->ii", 1), ("ij,k", 2), ("", 1), ("ab,bc,cd,da", 4), ("a.b", 1), ("ij...,j->i...", 2), ("iij->j", 1)])
        labels = [s.replace("...", "") for s in subscripts.split("->")[0].split(",")]
        arrays = [self.array(self.numbers(), (3,) * (len(s) + self.chance(0.15))) for s in labels][:count]
        return f"{text}({subscripts!r}, {', '.join(arrays)}{self.keywords(['out', 'dtype', 'order', 'casting'], 0.07)}{self.one(['', '', ', optimize=True', ', optimize=False'])})"

    def call_pad(self, text):
        a = self.array(self.numbers() if self.chance(0.8) else None)
        mode = self.one("constant edge linear_ramp maximum mean median minimum reflect symmetric wrap empty wrong".split())
        kw = {"constant": ", constant_values=(1, 2)", "linear_ramp": ", end_values=3", "maximum": ", stat_length=2", "mean": ", stat_length=(1, 2)", "reflect": ", reflect_type='odd'", "symmetric": ", reflect_type='odd'"}.get(mode, "")
        return f"{text}({a}, {self.one(['1', '2', '(1, 2)', '((1, 2),)', '((0, 1), (2, 0))', '0', '-1', '7', '1.5', '[[1]]'])}, {'mode=' if self.chance(0.5) else ''}{mode!r}{kw if self.chance(0.5) else ''})" if mode != "empty" else f"{text}({a}, 1).shape"

    def call_concatenate(self, text):
        return f"{text}({self.arrays()}{self.keywords(['axis', 'out', 'dtype', 'casting'], 0.25)})"

    def call_select(self, text):
        shape = self.shape()
        conditions = [self.array("?", shape) for _ in range(self.one([1, 2, 3]))]
        return f"{text}([{', '.join(conditions)}], [{', '.join(self.array(self.numbers(), shape) for _ in conditions)}]{self.keywords(['default'], 0.4)})"

    def call_piecewise(self, text):
        a = self.bind(self.make(self.numbers()))
        return f"{text}({a}, {self.one([f'[{a} < 0, {a} >= 0]', f'[{a} < 0]', f'{a} > 1', '[]'])}, {self.one(['[-1, 1]', '[lambda x: -x, lambda x: x + 1]', '[1, 2, 3]', '[5]'])})"

    def call_block(self, text):
        a, b = self.array(self.numbers(), (2, 2)), self.array(self.numbers(), (2, 2))
        return f"{text}({self.one([f'[{a}, {b}]', f'[[{a}, {b}], [{b}, {a}]]', f'[[{a}], [{b}]]', a, f'[{a}, [{b}]]', '[[1, 2], [3, 4]]', '[]', f'[[{a}, 1]]'])})"

    def call_interp(self, text):
        n = self.one([1, 3, 5])
        return f"{text}({self.array(self.numbers())}, np.arange({n}.0), {self.array(self.one('dfDi'), (n,))}{self.keywords(['left', 'right', 'period'], 0.2)})"

    def call_histogram(self, text):
        return f"{text}({self.array(self.numbers())}{self.keywords(['bins', 'range', 'density', 'weights'], 0.4)})"

    def call_searchsorted(self, text):
        a = self.bind(self.make(self.dtype(), (self.one([0, 1, 3, 5, 17]),)))
        return f"{text}(np.sort({a}), {self.array()}{self.keywords(['side', 'sorter'], 0.3)})"

    def call_take_along_axis(self, text):
        a = self.bind(self.make())
        axis = self.one(["0", "-1", "None", "1"])
        return f"{text}({a}, np.argsort({a}, axis={axis}), {axis})"

    def call_where(self, text):
        shape = self.shape()
        return f"{text}({self.array('?', shape)}, {self.array()}, {self.array()})" if self.chance(0.8) else f"{text}({self.array()})"

    def call_unravel_index(self, text):
        return f"{text}({self.indices()}, {self.shape_text()}{self.keywords(['order'], 0.3)})"

    def call_ravel_multi_index(self, text):
        return f"{text}(({self.indices()}, {self.indices()}), (3, 4){self.keywords(['mode', 'order'], 0.3)})"

    def call_lexsort(self, text):
        n = self.one([0, 1, 3, 5, 17])
        return f"{text}(({self.array(shape=(n,))}, {self.array(shape=(n,))}){self.keywords(['axis'], 0.2)})"

    def call_fromiter(self, text):
        return f"{text}(({self.one(['i', 'i / 2', 'str(i)', '(i, i)', 'i % 2 == 0'])} for i in range({self.one([0, 3, 40])})), {self.dtype_text()}{self.one(['', ', count=2', ', count=-1', ', 100'])})"

    def call_frombuffer(self, text):
        return f"{text}({self.one(['b' + repr('abcdefgh' * 2), 'bytearray(16)', 'b' + repr(''), 'np.arange(4.0)'])}{self.keywords(['dtype', 'count', 'offset'], 0.5)})"

    def call_fromstring(self, text):
        return f"{text}({self.one(['1 2 3', '1,2,,3', '1.5 x', '', ' 4 ', 'nan inf', '1, 2, 3, '])!r}, {self.one(['int', 'float', repr('f4'), 'bool'])}, sep={self.one([' ', ',', ', '])!r}{self.keywords(['count'], 0.2)})"

    def call_fromfunction(self, text):
        return f"{text}({self.one(['lambda i, j: i + j', 'lambda i, j: 1', 'lambda *i: i[0]'])}, {self.one(['(2, 3)', '(2,)', '(0, 2)'])}{self.keywords(['dtype'], 0.3)})"

    def call_as_strided(self, text):
        return f"{text}({self.bind(self.make('d', (5,), ''))}, {self.one(['(3,)', '(2, 2)', '(5, 1)', '()'])}, {self.one(['(8,)', '(16,)', '(8, 8)', '(0, 8)', '()', '(0,)'])}{self.keywords(['writeable'], 0.3)})[...]"

    def square(self, extra=(), wild=0.1):
        n = self.one([1, 2, 3, 3, 4, 0])
        layout = self.one(["", "", "F", "s", "r"]) + ("" if self.chance(wild) else "n")
        return self.array(self.one(["d", "d", "f", "D", "F", "q", "e"]), (*extra, n, n), layout), n

    def linalg(self):
        name = self.one("det slogdet inv eigvals eigvalsh cholesky qr svd svdvals solve lstsq pinv matrix_rank cond norm matrix_power eig eigh tensorsolve tensorinv multi_dot matrix_norm vector_norm trace diagonal cross outer".split())
        # LAPACK's singular value decomposition does not come to an end with infinities.
        a, n = self.square(self.one([(), (), (2,), (0,)]), 0 if name in ("svd", "svdvals", "lstsq", "pinv", "matrix_rank", "cond", "norm", "matrix_norm") else 0.1)
        text = f"np.linalg.{name}"
        if name == "solve":
            return name, f"{text}({a}, {self.array('d', self.one([(n,), (n, 2)]))})"
        if name == "lstsq":
            return name, f"{text}({self.array('d', (4, 3), 'n')}, {self.array('d', self.one([(4,), (4, 2)]), 'n')}{self.keywords(['rcond'], 0.5)})"
        if name == "matrix_power":
            return name, f"{text}({a}, {self.one(['0', '1', '2', '3', '-1', '5', '2.0'])})"
        if name == "multi_dot":
            return name, f"{text}([{', '.join(self.array('d', (3, 3)) for _ in range(self.one([2, 3, 4])))}])"
        if name in ("cholesky", "eigh", "eigvalsh"):
            return name, f"{text}({a} @ np.conj({a}).swapaxes(-1, -2) + 20 * np.eye({n}){self.keywords(['UPLO'], 0.3) if name != 'cholesky' else self.one(['', ', upper=True'])})"
        if name == "tensorsolve":
            return name, f"{text}(np.eye(6).reshape(2, 3, 6), {self.array('d', (2, 3))})"
        if name == "tensorinv":
            return name, f"{text}(np.eye(6).reshape(2, 3, 6), {self.one(['1', '2', '3', '0'])})"
        if name in ("cross", "outer"):
            return name, f"{text}({self.array(self.numbers(), (3,))}, {self.array(self.numbers(), (3,))})"
        names = {"qr": ["mode"], "svd": ["full_matrices", "compute_uv", "hermitian"], "norm": ["ord", "axis", "keepdims"], "vector_norm": ["ord", "axis", "keepdims"], "matrix_norm": ["ord", "keepdims"],
                 "pinv": ["rcond", "hermitian", "rtol"], "matrix_rank": ["tol", "hermitian", "rtol"], "trace": ["offset", "dtype"], "diagonal": ["offset"]}.get(name, [])
        kw = "".join(f", {n}={self.argument(n, name)}" for n in names if self.chance(0.35))
        return name, f"{text}({a}{kw})"

    def method_view(self, a):
        return f"{a}.view({self.one(['', repr('u1'), repr('i4'), repr('f8'), repr('S4'), 'np.ndarray', 'Sub', repr('i4,i4'), 'np.recarray', 'dtype=' + repr('V8'), 'type=Info', repr('f4') + ', Sub', 'np.float32'])})"

    def method_getfield(self, a):
        return f"{a}.getfield({self.dtype_text()}{self.one(['', ', 0', ', 4', ', offset=1', ', -1'])})"

    def method_setflags(self, a):
        return f"({a}.setflags({self.one(['write=False', 'write=True', 'align=False', 'uic=False', 'write=0', 'align=True', '', 'False'])}), str({a}.flags))"

    def method_setfield(self, a):
        return f"{a}.setfield({self.array()}, {self.dtype_text()}{self.one(['', ', 0', ', 2'])})"

    def method_dumps(self, a):
        return f"pickle.loads({a}.dumps())"  # the bytes show which strings are the same object

    def method_partition(self, a):
        return f"({a}.partition({self.one(['0', '1', '-1', '[0, 2]', '1.0', '9'])}{self.keywords(['axis', 'kind'], 0.3)}), {a})"

    # The next case

    KINDS = [(function, 34), (masked, 7), (method, 13), (ufunc, 15), (ufunc_method, 8), (operator, 9), (scalars, 8), (getitem, 6), (setitem, 6), (printing, 5), (dtypes, 5), (creation, 6), (conversion, 4), (random_numbers, 5), (linalg, 4)]

    def case(self):
        self.vars, self.last, self.preferred = {}, self.one(SHAPES), None
        kinds, weights = zip(*self.KINDS)
        name, code = self.r.choices(kinds, weights)[0](self)
        return {"name": name, "vars": dict(self.vars), "code": code}


def cases(seed, count, only=None):
    """`count` cases, those of a seed are always the same."""
    source = Cases(seed)
    made = 0
    while made < count:
        case = source.case()
        if only is None or only in case["name"]:
            made += 1
            yield case
