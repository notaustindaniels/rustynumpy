"""Numbers as text: base_repr, binary_repr, format_float_*, format and str of scalars, NumpyVersion."""

import values as v

FLOATS = [
    "0.0", "-0.0", "1.0", "-1.5", "0.1", "1/3", "2/3", "100.0", "123456.789", "1e16", "1e15", "9999999999999998.0", "1e-4", "1e-5", "9.5", "0.5",
    "99.5", "0.05", "1e22", "1e23", "5e-324", "1.7976931348623157e308", "2.2250738585072014e-308", "np.nan", "np.inf", "-np.inf", "1e100",
    "3.14159265358979", "1234567.0", "0.00012345", "65504.0", "3.4028235e38", "1e-45", "9.999999e9", "2.5", "1e3",
]  # fmt: skip
SPECS = [
    "", "", "d", "x", "b", "o", "X", "n", "c", "e", ".3e", "f", ".2f", "g", ".4g", "%", ".1%", ">10", "<10", "^10", "*^12", "+", "-", " ", "+.3f", "010.2f",
    ",", ",.2f", "_", "_x", "#x", "#b", "10", "s", "10s", ".2s", "r", "=+8", "z.1f", "\u00e9>5", "E", "G", ".0f", ".0e", "08d", "<", ".", "10.",
]  # fmt: skip


def scalar(rng):
    """A scalar of any type."""
    chosen = rng.random()
    if chosen < 0.45:
        name = rng.choice(["float64", "float64", "float32", "float16", "complex128", "complex64"])
        value = rng.choice(FLOATS) if rng.random() < 0.7 else repr(rng.uniform(-1, 1) * 10 ** rng.randint(-20, 20))
        if name.startswith("complex"):
            value = f"complex({value}, {rng.choice(FLOATS)})"
        return f"np.{name}({value})"
    if chosen < 0.85:
        return v.scalar(rng)
    return rng.choice(
        [
            f"np.str_({v.text(rng)!r})", f"np.bytes_({v.data(rng)!r})", "np.void(b'ab')", "np.zeros((), 'i4,f8')[()]", "np.datetime64('2020-01-02')",
            "np.timedelta64(5, 's')", "np.timedelta64(5)", "np.datetime64('NaT')", "np.array(2.5)", "np.array([1, 2])", "np.zeros((), [('a', 'M8[D]'), ('b', 'S2')])[()]",
        ]
    )  # fmt: skip


def integer(rng):
    """Something that is an integer, or not quite."""
    usual = [str(rng.randint(-20, 300)), str(rng.choice(v.EDGES)), v.scalar(rng, v.INTEGERS)]
    return v.mostly(rng, usual, ["np.array(5)", "True", "1.5", "np.float64(7)", "'12'", "None", "np.array([1, 2])", "np.bool(True)"])


def bases(rng):
    n = integer(rng)
    if rng.random() < 0.5:
        width = v.mostly(rng, ["", "", f", {rng.randint(0, 70)}", ", width=None"], [", -3", ", 2.5", ", '5'", ", np.int8(8)", ", True"])
        return f"np.binary_repr({n}{width})"
    base = v.mostly(rng, ["", *(f", {b}" for b in (2, 3, 10, 16, 36, 8))], [", 1", ", 0", ", 37", ", -2", ", 2.5", ", None", ", np.int8(7)"])
    padding = v.mostly(rng, ["", "", f", padding={rng.randint(0, 9)}"], [", padding=-1", ", padding=1.5", ", padding=None"])
    return f"np.base_repr({n}{base}{padding})"


def floats(rng):
    """format_float_positional and format_float_scientific with all arguments."""
    x = v.mostly(
        rng, [scalar(rng), rng.choice(FLOATS), f"np.{rng.choice(['float32', 'float16'])}({rng.choice(FLOATS)})"], ["5", "np.int8(5)", "'1.5'", "1j", "np.array(1.5)", "None", "True", "[1.5]"]
    )
    digits = [str(n) for n in (0, 1, 2, 3, 5, 8, 17, 20, 40)]
    wrong = ["-1", "1.5", "'2'", "2**31", "10**20", "True", "np.int8(3)", "20000"]
    arguments = dict(
        precision=(0.5, v.mostly(rng, digits, wrong)),
        unique=(0.4, v.mostly(rng, ["True", "False", "False"], ["0", "None", "'x'"])),
        trim=(0.5, v.mostly(rng, ["'k'", "'.'", "'0'", "'-'"], ["'x'", "''", "None", "b'k'", "'kk'", "5"])),
        sign=(0.2, v.mostly(rng, ["True", "False"], ["None", "1"])),
        pad_left=(0.25, v.mostly(rng, digits, wrong)),
        min_digits=(0.25, v.mostly(rng, digits, wrong)),
    )
    if rng.random() < 0.5:
        arguments["exp_digits"] = (0.3, v.mostly(rng, digits, wrong))
        return f"np.format_float_scientific({x}{v.keywords(rng, **arguments)})"
    arguments["fractional"] = (0.3, rng.choice(["True", "False"]))
    arguments["pad_right"] = (0.25, v.mostly(rng, digits, wrong))
    return f"np.format_float_positional({x}{v.keywords(rng, **arguments)})"


def formats(rng):
    x = scalar(rng)
    spec = rng.choice(SPECS)
    chosen = rng.random()
    if chosen < 0.5:
        return f"format({x}, {spec!r})"
    if chosen < 0.6:
        return f"{x}.__format__({rng.choice([repr(spec), '5', 'None', repr(spec.encode())])})"
    if chosen < 0.75:
        return f"x = {x}\nrepr(x), str(x), f'{{x}}', '%s' % (x,), ascii(x)"
    if chosen < 0.9:
        return f"'%{rng.choice(['d', 's', 'r', '5.2f', 'x', 'g', 'e', '+d', '05d', 'c', 'i', 'a', '.3s'])}' % ({x},)"
    legacy = rng.choice(["'1.13'", "'1.21'", "'1.25'", "'2.1'", "'2.2'", "False"])
    return f"with np.printoptions(legacy={legacy}):\n    result = repr({x}), str({x})\nresult"


VERSIONS = ["1.8.0", "1.9.0", "1.10.0", "2.0.0", "1.9.0rc1", "1.9.0b2", "1.9.0a1", "1.9.0.dev-f16acvda", "1.9.0.dev1+abc", "2.5.3", "1.9.0rc2.dev0", "2.10.1"]


def versions(rng):
    a = rng.choice(VERSIONS)
    b = v.mostly(rng, [repr(rng.choice(VERSIONS)), f"np.lib.NumpyVersion({rng.choice(VERSIONS)!r})"], ["'1.9'", "''", "5", "None", "b'1.9.0'"])
    if rng.random() < 0.8:
        return f"np.lib.NumpyVersion({a!r}) {rng.choice(['<', '<=', '==', '!=', '>', '>='])} {b}"
    return f"n = np.lib.NumpyVersion({b if rng.random() < 0.3 else repr(a)})\nn, n.vstring, n.version, n.major, n.minor, n.bugfix, n.pre_release, n.is_devversion"


def case(rng):
    return rng.choices([bases, floats, formats, versions], [3, 5, 5, 1])[0](rng)
