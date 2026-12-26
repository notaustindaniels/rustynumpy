"""The text of arrays and scalars.

Checklist:

* ``arrays``: str, repr, array2string, array_repr and array_str with all arguments, under
  set_printoptions and printoptions with every option, for all dtypes
* ``numbers``: format_float_positional and format_float_scientific with all arguments
* ``scalars``: str, repr and format of scalars, also in legacy modes
* ``settings``: get_printoptions, set_printoptions and printoptions with wrong arguments
"""

import math
import struct

import values as v
from areas.subclasses import complete

DTYPES = [*v.BOOL, *v.INTEGERS, *v.TIMES, *v.STRINGS, *v.STRUCTS, "O", "V4"]

DIGITS = ["0", "1", "2", "3", "4", "5", "6", "8", "10", "12", "17", "20", "30"]


def float_bits(rng, size):
    """Any float of a size: most are very large or very small."""
    return struct.unpack(f"<{'_eefffddddd'[size]}", rng.randbytes(size))[0]


def finite(rng, size=8):
    """A float with few digits, an edge of the type, or random bits, as source code."""
    chosen = rng.random()
    if chosen < 0.3:
        return repr(round(rng.uniform(-10, 10), rng.randint(0, 6)))
    if chosen < 0.45:
        return repr(float(rng.randint(-(10**6), 10**6)) * 10.0 ** rng.randint(-12, 12))
    if chosen < 0.6:
        return rng.choice([x for x in v.FLOAT_EDGES if "nan" not in x and "inf" not in x])
    if chosen < 0.8:
        return f"{10.0 ** rng.uniform(-6, 9):.{rng.randint(1, 17)}g}"
    x = float_bits(rng, size)
    return repr(x) if math.isfinite(x) else "0.0"


def number(rng, size=8):
    return rng.choice(["np.nan", "np.inf", "-np.inf"]) if rng.random() < 0.08 else finite(rng, size)


def floats(rng):
    """An array of floats or complex numbers whose texts have different lengths."""
    code = rng.choice(["f2", "f4", "f8", "f8", "c8", "c16"])
    size = int(code[1:]) // (2 if code[0] == "c" else 1)
    shape = v.shape(rng, rng.choice([0, 1, 1, 1, 2, 2, 3]))
    if math.prod(shape) > 40:
        shape = (rng.randint(1, 12),)
    # Often numbers of a similar size.
    similar = rng.random() < 0.5
    scale = 10.0 ** rng.randint(-8, 10)

    def part():
        if similar and rng.random() < 0.95:
            return repr(float(f"{rng.uniform(-1, 1) * scale:.{rng.randint(1, 9)}g}"))
        return number(rng, size)

    def element():
        return f"complex({part()}, {part()})" if code[0] == "c" else part()

    if 0 in shape:
        return f"np.zeros({shape}, {code!r})"
    return f"np.array({v.nested(rng, shape, element)}, {v.swapped(rng, code, 0.1)!r})"


OBJECTS = ["None", "'a'", "'it\\'s'", "[1, 2]", "(1,)", "{}", "1.5", "10**20", "np.float32(0.1)", "np.arange(3)", "'a\\nb'", "np.array(1)", "b'x'", "np.int8(3)", "1j", "Ellipsis", "[]", "np.datetime64('2020')"]


def summarized(rng):
    """An array with more elements than the default threshold, also as an element of itself."""
    shape = rng.choice([(1001,), (1000,), (40, 30), (2, 3, 200), (334, 3), (7, 11, 13), (1, 1200), (2000, 0), (3, 1, 500)])
    size = math.prod(shape)
    if rng.random() < 0.5:
        dtype = rng.choice(DTYPES)
        return f"np.full({shape}, {v.element(rng, dtype)}, {dtype!r})"
    return rng.choice([f"np.arange({size})", f"np.arange({size}.)", f"np.linspace(-1, 1, {size})"]) + f".reshape({shape})"


def recursive(rng):
    """An array of objects that has itself as an element, or a list with itself."""
    return rng.choice(
        [
            "np.array([None, 1], dtype=object)\na[0] = a",
            "np.array([[None, 1], [2, 'x']], dtype=object)\na[1, 0] = [a]",
            "np.array(None)\na[()] = a",
            "np.array([None], dtype=[('a', object), ('b', 'i4')])\na['a'][0] = a",
        ]
    )


def printable(rng):
    """An array of any dtype, as source code."""
    chosen = rng.random()
    if chosen < 0.02:
        return recursive(rng) if rng.random() < 0.3 else summarized(rng)
    if chosen < 0.4:
        return floats(rng)
    shape = v.shape(rng, None, 5) if rng.random() < 0.8 else v.shape(rng, 1, 30)
    if chosen < 0.45:
        return f"np.array({v.nested(rng, v.shape(rng, rng.choice([1, 1, 2]), 3), lambda: rng.choice(OBJECTS))}, dtype=object)"
    if chosen < 0.5:
        text = v.nested(rng, v.shape(rng, rng.choice([0, 1, 1, 2]), 3), lambda: repr(rng.choice([*v.WORDS, "a\nb", "it's", 'say "a"', "\t", "\\"])))
        return f"np.array({text}, dtype={rng.choice(['np.dtypes.StringDType()', 'np.dtypes.StringDType(na_object=None)', repr('U'), 'object'])})"
    if chosen < 0.58:
        # Fields of all kinds, with titles, subarrays and nested structures.
        fields = [rng.choice(["i1", ">i4", "f4", "f8", "?", "S3", "U2", "M8[D]", "m8[s]", "O", "c8", "V2"]) for _ in range(rng.randint(1, 3))]
        shapes = [rng.choice([(), (), (), (2,), (1, 2), (0,), (3, 4)]) for _ in fields]
        dtype = [(name, field, s) if s else (name, field) for name, field, s in zip("abc", fields, shapes)]
        return f"np.array({v.nested(rng, v.shape(rng, rng.choice([0, 1, 1, 2]), 3), lambda: v.element(rng, dtype))}, {dtype})"
    dtype = rng.choice([*DTYPES, "V0"])
    return v.array(rng, v.swapped(rng, dtype) if dtype != "V0" else "S1", shape, 0.2)


FORMATTERS = [
    "{'int': hex}", "{'all': str}", "{'float_kind': '{:.2f}'.format}", "{'int_kind': lambda x: '<%d>' % x}",
    "{'complex_kind': repr, 'float': repr}", "{'object': lambda x: 'O'}", "{'numpystr': len}", "{'bool': int}",
    "{'str_kind': repr}", "{'datetime': str, 'timedelta': repr}", "{'all': lambda x: None}", "{'float': None}",
    "{'void': str}", "{}", "{'longfloat': str}", "{'complexfloat': '{:.1f}'.format}", "{'all': lambda x: 'a\\nbc'}",
]  # fmt: skip


def options(rng, **names):
    """Print options as keyword arguments. Some functions have other names for them."""
    text = v.keywords(
        rng,
        precision=(0.35, v.maybe_odd(rng, rng.choice(DIGITS))),
        threshold=(0.25, v.maybe_odd(rng, rng.choice(["0", "1", "3", "5", "10", "sys.maxsize", "np.inf", "2.5"]))),
        edgeitems=(0.25, v.maybe_odd(rng, rng.choice(["0", "1", "2", "3", "10"]))),
        linewidth=(0.25, v.maybe_odd(rng, rng.choice(["0", "1", "10", "20", "40", "75", "200"]))),
        suppress=(0.2, rng.choice(["True", "True", "False", "1"])),
        formatter=(0.1, v.maybe_odd(rng, rng.choice(FORMATTERS))),
        sign=(0.2, v.maybe_odd(rng, rng.choice(["'+'", "' '", "'-'", "True"]))),
        floatmode=(0.3, v.maybe_odd(rng, repr(rng.choice(["fixed", "unique", "maxprec", "maxprec_equal", "maxprec"])))),
        legacy=(0.15, v.maybe_odd(rng, rng.choice(["'1.13'", "'1.13'", "'1.21'", "'1.25'", "'2.1'", "'2.2'", "False", "'3.0'", "0"]))),
    )
    for name, new in names.items():
        text = text.replace(f", {name}=", f", {new}=")
    return text


def general_options(rng):
    """The options of `set_printoptions`, which are more than those of `array2string`."""
    return options(rng) + v.keywords(
        rng,
        nanstr=(0.1, v.maybe_odd(rng, rng.choice(["'NaN'", "'missing'", "''"]))),
        infstr=(0.1, v.maybe_odd(rng, rng.choice(["'Infinity'", "'oo'", "''"]))),
        override_repr=(0.02, rng.choice(["lambda x: 'X'", "None", "1"])),
    )


@complete
def arrays(rng):
    a = printable(rng)
    if rng.random() < 0.1:
        a += rng.choice([".view(np.matrix)", ".view(Info)", "[..., None]", ".view(np.recarray)"])
    own = options(rng, linewidth="max_line_width", suppress="suppress_small")
    own += v.keywords(
        rng,
        separator=(0.25, v.maybe_odd(rng, rng.choice(["', '", "','", "''", "'\\n'", "'  '", "' | '"]))),
        prefix=(0.2, v.maybe_odd(rng, rng.choice(["'x = '", "' ' * 30", "''"]))),
        suffix=(0.2, v.maybe_odd(rng, rng.choice(["')'", "' ' * 30", "''"]))),
    )
    three = v.keywords(
        rng,
        max_line_width=(0.4, v.maybe_odd(rng, rng.choice(["0", "10", "30", "100"]))),
        precision=(0.4, v.maybe_odd(rng, rng.choice(DIGITS))),
        suppress_small=(0.3, "True"),
    )
    call = rng.choice(
        [
            "repr(a), str(a)",
            "repr(a), str(a)",
            f"np.array2string(a{own})",
            f"np.array2string(a{own})",
            f"np.array_repr(a{three})",
            f"np.array_str(a{three})",
            "f'{a}'",
            "print(a, repr(a))",
        ]
    )
    text = f"a = {a}\n"
    settings = general_options(rng)[2:]
    if rng.random() < 0.5 and settings:
        if rng.random() < 0.6:
            text += f"np.set_printoptions({settings})\n"
        else:
            text += f"with np.printoptions({settings}):\n    r = {call}\n"
            call = "r"
    return text + call


def one_number(rng):
    """A number to print alone."""
    size = rng.choice([2, 4, 8])
    text = number(rng, size)
    chosen = rng.random()
    if chosen < 0.8:
        return f"np.float{8 * size}({text})"
    if chosen < 0.9:
        return text
    return rng.choice([v.number(rng), v.odd(rng), "np.array(1.5)", "np.array([0.1], 'f4')", "np.float32(0.1).astype('>f4')"])


@complete
def numbers(rng):
    x = one_number(rng)
    small = ["0", "1", "2", "3", "5", "10", "20", "None"]
    common = dict(
        precision=(0.5, v.maybe_odd(rng, rng.choice([*DIGITS, "None", "60"]))),
        unique=(0.2, "True"),
        trim=(0.4, v.maybe_odd(rng, rng.choice(["'k'", "'.'", "'0'", "'-'", "'-'"]), 0.05)),
        sign=(0.3, rng.choice(["True", "False", "1"])),
        pad_left=(0.3, v.maybe_odd(rng, rng.choice(small))),
        min_digits=(0.3, v.maybe_odd(rng, rng.choice(small))),
    )
    if rng.random() < 0.3:
        common["unique"] = (1, "False")
        if rng.random() < 0.95:
            common["precision"] = (1, rng.choice(DIGITS))
    if rng.random() < 0.5:
        return f"np.format_float_scientific({x}{v.keywords(rng, exp_digits=(0.3, v.maybe_odd(rng, rng.choice(small))), **common)})"
    common["fractional"] = (0.4, rng.choice(["True", "False", "False"]))
    common["pad_right"] = (0.3, v.maybe_odd(rng, rng.choice(small)))
    return f"np.format_float_positional({x}{v.keywords(rng, **common)})"


FORMAT_SPECS = ["", "s", "r", "d", "5", ">10", "<8", ".2f", ".3g", "e", "+.1e", "08.3f", "x", "%", ",", "n", "^12.4", "=+8"]


@complete
def scalars(rng):
    chosen = rng.random()
    size = rng.choice([2, 4, 8])
    if chosen < 0.4:
        s = f"np.float{8 * size}({number(rng, size)})"
    elif chosen < 0.6:
        size = max(size, 4)
        s = f"np.complex{16 * size}(complex({number(rng, size)}, {number(rng, size)}))"
    elif chosen < 0.7:
        s = f"np.{rng.choice(['str_', 'bytes_'])}({v.element(rng, 'S3')}{rng.choice(['', '.decode()', ' * 3'])})"
    else:
        dtype = rng.choice([*v.BOOL, *v.INTEGERS, *v.TIMES, *v.STRINGS, *v.STRUCTS, "V4"])
        s = f"np.array([{v.element(rng, dtype)}], {dtype!r})[0]"
    call = rng.choice(["repr(s), str(s)", "repr(s), str(s)", f"format(s, {rng.choice(FORMAT_SPECS)!r})", "f'{s!r:>20}|{s}'", "'%s %r' % (s, s)", "'%.3f' % s", "repr(s.item()), str(np.array(s))"])
    settings = general_options(rng)[2:] if rng.random() < 0.3 else ""
    text = f"s = {s}\n"
    if settings:
        text += f"np.set_printoptions({settings})\n"
    return text + call


@complete
def settings(rng):
    wrong = ", ".join(f"{name}={v.odd(rng)}" for name in rng.sample("precision threshold edgeitems linewidth suppress nanstr infstr formatter sign floatmode legacy override_repr".split(), rng.randint(0, 2)))
    text = rng.choice(["np.set_printoptions({})\nnp.get_printoptions()", "with np.printoptions({}) as p:\n    r = np.get_printoptions()\nr == p, np.get_printoptions()", "np.set_printoptions({})\nr = repr(np.arange(3.0) / 3)\nr"])
    return text.format(wrong if rng.random() < 0.6 else general_options(rng)[2:])


GROUPS = {arrays: 10, numbers: 6, scalars: 4, settings: 1}


def case(rng):
    return rng.choices(list(GROUPS), GROUPS.values())[0](rng)
