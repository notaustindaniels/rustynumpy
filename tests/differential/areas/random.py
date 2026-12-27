"""Random numbers: seeds, bit generators, and the methods of Generator and RandomState.

Each piece of code makes a generator from a fixed seed, uses it, and leaves it in a
variable. So the numbers are compared, and also the state that the generator is in
afterwards. `case` chooses between

* seeds and `SeedSequence`,
* bit generators: their state, jumps, raw output, interfaces and pickles,
* the distributions, with parameters that are numbers or arrays,
* integers,
* samples from a population, and shuffling,
* distributions of vectors,
* everything about generators that is not a distribution.
"""

import values as v

BIT_GENERATORS = ["PCG64", "PCG64DXSM", "MT19937", "Philox", "SFC64"]

# The parameters of the distributions: their names and what they have to be, which is
# the name of a list below. A `?` marks those that can be left out.
SHARED = {
    "beta": "a positive, b positive",
    "binomial": "n trials, p probability",
    "chisquare": "df positive",
    "exponential": "scale? scale",
    "f": "dfnum positive, dfden positive",
    "gamma": "shape scale, scale? scale",
    "geometric": "p success",
    "gumbel": "loc? real, scale? scale",
    "hypergeometric": "ngood trials, nbad trials, nsample few",
    "laplace": "loc? real, scale? scale",
    "logistic": "loc? real, scale? scale",
    "lognormal": "mean? real, sigma? scale",
    "logseries": "p series",
    "negative_binomial": "n positive, p success",
    "noncentral_chisquare": "df positive, nonc nonc",
    "noncentral_f": "dfnum positive, dfden positive, nonc nonc",
    "normal": "loc? real, scale? scale",
    "pareto": "a positive",
    "poisson": "lam? lam",
    "power": "a positive",
    "rayleigh": "scale? scale",
    "standard_cauchy": "",
    "standard_exponential": "",
    "standard_gamma": "shape scale",
    "standard_normal": "",
    "standard_t": "df positive",
    "triangular": "left left, mode mode, right right",
    "uniform": "low? low, high? high",
    "vonmises": "mu real, kappa kappa",
    "wald": "mean positive, scale positive",
    "weibull": "a scale",
    "zipf": "a exponent",
}
GENERATOR = SHARED | {"random": ""}
# RandomState never returns if `a` or `kappa` are very large.
MODULE = SHARED | {"zipf": "a small_exponent", "vonmises": "mu real, kappa small_kappa"}
LEGACY = MODULE | {"random_sample": "", "random": "", "tomaxint": ""}

# Values on both sides of the limits at which the algorithms change.
KINDS = {
    "real": "0 1 -1.0 2.5 -7.25 0.1 1e10 -1e-10 1e300 3 -3.5 100",
    "positive": "1 1.0 0.5 2 3.7 0.05 0.999 1.001 10 33.3 1e-3 1e5 1e8 1e-110 1e-300 1e300 5e-324",
    "scale": "0 0.0 1 1.0 0.5 2 3.7 0.05 0.999 1.001 10 1e-3 1e5 1e8 1e-300 1e300",
    "probability": "0 1 0.0 1.0 0.5 0.1 0.3 0.7 0.9 0.501 0.05 0.95 1e-5 1e-20 0.999999",
    "success": "1 1.0 0.5 0.1 0.333 0.334 0.7 0.9 0.05 1e-5 1e-12 1e-20 0.999999",
    "series": "0 0.0 0.5 0.1 0.9 0.999 0.3 1e-10 0.999999999",
    "nonc": "0 0.0 1 0.5 3.5 10 100 1e-5 1e5",
    "lam": "0 0.0 1 0.5 5.5 9.99 10 10.0 30 100 1e4 1e10 1e18 1e-10",
    "kappa": "0 0.0 1 0.5 5 100 1e-9 1e-8 1e-6 1e-5 1e6 1.1e6 1e10",
    "small_kappa": "0 0.0 1 0.5 5 100 1e-9 1e-8 1e-6 1e-5 1e6 1.1e6",
    "exponent": "1.5 2 3 1.1 1.01 5.5 10 1000 1024 1025 2000 1e5",
    "small_exponent": "1.5 2 3 1.1 1.01 5.5 10 1000 1024",
    "trials": "0 1 2 5 10 20 30 50 61 100 1000 10**5 10**8",
    "few": "0 1 2 3 5 9 10 11 12 20",
    "left": "0 -1 -2.5 0.0 -1e10",
    "mode": "0 0.5 1 0.25",
    "right": "1 1.5 2 1e10 3",
    "low": "0 -1 -2.5 0.0 0.5 -1e10",
    "high": "1 1.5 2 1e10 3 0.5",
}
# Anything between: the smallest and the largest power of ten, or bounds for even distributions.
RANGES = {
    "real": (-20, 20), "probability": (0, 1), "success": (0.001, 1), "series": (0, 0.9999), "trials": (0, 300), "few": (0, 40),
    "left": (-2, 0), "mode": (0, 1), "right": (1, 3), "low": (-5, 1), "high": (1, 5),
}  # fmt: skip
POWERS = {
    "positive": (-3, 3), "scale": (-3, 3), "nonc": (-2, 2), "lam": (-2, 4), "kappa": (-7, 7), "small_kappa": (-7, 6),
    "exponent": (0.02, 3), "small_exponent": (0.02, 2),
}  # fmt: skip
ODD_NUMBERS = ["-1", "-0.0", "0", "2", "1.5", "-2.5", "np.nan", "-np.inf", "-1e308"]
HUGE_NUMBERS = ["np.inf", "1e308", "2**63", "10**400", "2**62"]
ODD_OBJECTS = ["None", "'a'", "'1.5'", "1j", "True", "[]", "[[]]", "{}", "np.array(0.5, dtype=object)", "np.array('x')",
               "np.complex128(1)", "np.timedelta64(3, 's')", "np.array([None])", "[0.5, 'a']", "[[1, 2], [3]]", "b'1'"]  # fmt: skip

SIZES = ["(2, 3)", "3", "4", "()", "(3,)", "[2, 2]", "1", "(1, 2)", "7", "(2, 1, 3)", "np.int64(3)"]
ODD_SIZES = ["0", "True", "(0, 3)", "-1", "(-1, 2)", "2.0", "'3'", "(2, 'a')", "(2, 2.0)", "np.array(3)", "np.array([2, 3])",
             "2**62", "(2**40, 2**40)", "10**20", "(1,) * 65", "{}", "[[1, 2]]", "range(1, 3)", "np.float64(2)"]  # fmt: skip
# Seldom taken branches need many draws.
LARGE_SIZES = ["300", "1000", "3000"]


def choose(rng, text):
    return rng.choice(text.split())


def size(rng, shape=()):
    """The value of a `size` argument, or `None` for no argument.

    Most of the time the size fits parameters of a shape.
    """
    if rng.random() < 0.4:
        return None
    if rng.random() < 0.08:
        return rng.choice(["None", *ODD_SIZES])
    if shape and rng.random() < 0.95:
        return str(rng.choice([(), (), (2,), (1, 3)]) + shape)
    return rng.choice(LARGE_SIZES if rng.random() < 0.2 else SIZES)


# Seeds and generators --------------------------------------------------------


def integer(rng):
    """A non-negative integer that takes one or more words."""
    return rng.choice(["0", "1", "42", "12345", "2**32 - 1", "2**32", "2**64 - 1", "2**64", "2**70 + 3", "10**40"])


def seed(rng, odd=0.0):
    """A seed for a new bit generator. All seeds have the same effect in every process."""
    if rng.random() < odd:
        return rng.choice([
            "-1", "1.0", "'abc'", "'12'", "'0x1f'", "[1, -1]", "[[1, 2], [3, 4]]", "[1.5]", "[1, None]", "{1: 2}", "{3}",
            "np.float64(3)", "np.int8(-1)", "np.array([1.0])", "np.array([[1, 2]], dtype=np.uint32)", "b'ab'", "1j",
            "np.array(3)", "np.array(3, dtype=np.uint32)", "np.random.SeedSequence", "object", "np.array([1, -2])",
            "['1', 'x']", "[b'1']", "np.array(['1', '23'])", "np.timedelta64(5)", "np.datetime64(5, 's')", "'0xzz'",
            "np.random.bit_generator.SeedlessSeedSequence()", "np.random.PCG64(3)", "'1 '", "'1_000'", "['0x', 1]",
        ])  # fmt: skip
    chosen = rng.random()
    if chosen < 0.55:
        return integer(rng)
    if chosen < 0.65:
        return f"np.{rng.choice(['uint8', 'int64', 'uint64', 'int16'])}({rng.randint(0, 127)})"
    if chosen < 0.8:
        items = [integer(rng) for _ in range(rng.randint(0, 9))]
        if rng.random() < 0.3:
            items.append(rng.choice(["'77'", "'0xabcdef0123456789'", "np.uint8(3)", "True", "np.uint64(2**63)"]))
        return "[" + ", ".join(items) + "]"
    if chosen < 0.9:
        values = [rng.randint(0, 200) for _ in range(rng.randint(1, 6))]
        dtype = rng.choice(["u1", "i4", "u4", "i8", "u8", "O", ">u4"])
        return v.laid_out(rng, f"np.array({values}, dtype={dtype!r})", (len(values),), 0.3)
    return rng.choice([f"np.random.SeedSequence({integer(rng)}, spawn_key=(1, 2))", "(1, 2, 3)", "range(5)", "True"])


def bit_generator(rng, odd=0.0):
    name = rng.choice(BIT_GENERATORS)
    if name == "Philox" and rng.random() < 0.4:
        wrong = ["-1", "2**128", "2**256", "[1, 2, 3]", "1.5", "'a'", "np.array([1, 2, 3, 4])", "None"]
        counter = rng.choice(["0", "5", "2**255 + 1", "[1, 2, 3, 4]", "np.array([1, 2, 3, 2**63], dtype=np.uint64)", "[2**64 - 1] * 4"])
        key = rng.choice(["0", "5", "2**127 + 1", "[1, 2]", "np.array([1, 2**63], dtype=np.uint64)", "2**64 - 1"])
        if rng.random() < odd:
            counter = rng.choice(wrong)
        if rng.random() < odd:
            key = rng.choice(wrong)
        first = f"key={key}"
        if rng.random() < 0.3 or key == "None":
            first = f"seed={seed(rng)}"
        if rng.random() < odd / 2:
            first = f"seed={seed(rng)}, key={key}"
        return f"np.random.Philox({first}{v.keywords(rng, counter=(0.6, counter))})"
    return f"np.random.{name}({seed(rng, odd)})"


def generator(rng):
    if rng.random() < 0.3:
        return f"np.random.default_rng({integer(rng)})"
    return f"np.random.Generator({bit_generator(rng)})"


def random_state(rng):
    if rng.random() < 0.25:
        return f"np.random.RandomState({bit_generator(rng)})"
    return f"np.random.RandomState({rng.choice(['0', '12345', '[1, 2, 3]', 'np.array([5, 6])', '2**32 - 1'])})"


def sequence_case(rng):
    """`SeedSequence`"""
    if rng.random() < 0.1:
        name = rng.choice(["_coerce_to_uint32_array", "_int_to_uint32_array"])
        return f"np.random.bit_generator.{name}({seed(rng, 0.4)})"
    if rng.random() < 0.1:
        return own_sequence(rng)
    if rng.random() < 0.05:
        s = "s = np.random.bit_generator.SeedlessSeedSequence()\n"
        return s + rng.choice(["s.spawn(2)", "s.spawn(-1)", "s.generate_state(3)", "np.random.PCG64(s)", "import copy\ncopy.copy(s)"])  # fmt: skip
    arguments = [seed(rng, 0.1)]
    for name, usual, unusual in [
        ("spawn_key", "() (1,) [1,2] (2**40,3) np.array([7,8]) (0,)", "3 (-1,) ('a',) ((1,2),) None (1.5,) '12' ['0x10']"),
        ("pool_size", "4 5 8 13 np.int64(6)", "3 0 -1 4.0 None '4' True 2**70"),
        # NumPy never returns from `spawn` if there are 2**32 children.
        ("n_children_spawned", "0 1 5 np.uint8(3)", "-1 1.5 None 2**32 2**32-9 'a'"),
    ]:
        if rng.random() < 0.3:
            arguments.append(f"{name}={v.mostly(rng, usual.split(), unusual.split())}")
    lines = [f"s = np.random.SeedSequence({', '.join(arguments)})"]
    for _ in range(rng.randint(1, 3)):
        words = v.mostly(rng, ["0", "1", "4", "5", "9", "np.int64(3)"], ["-1", "2.0", "None", "True", "(2,)", "'a'"])
        dtype = v.mostly(rng, ["np.uint32", "np.uint64", "'uint64'", "'u4'"], ["'>u4'", "'>u8'", "np.int64", "None", "'x'", "float"])
        children = v.mostly(rng, ["0", "1", "3", "np.int64(2)"], ["-1", "2.0", "None", "True"])
        lines.append(rng.choice([
            f"a = s.generate_state({words})",
            f"a = s.generate_state({words}, {dtype})",
            f"b = [(c, c.pool, c.generate_state(2)) for c in s.spawn({children})]",
            "c = s.pool, s.state, s.entropy, s.spawn_key, s.pool_size, s.n_children_spawned",
            "import copy, pickle\nd = pickle.loads(pickle.dumps(s))\nd = d, d.pool, copy.deepcopy(s).pool, s.__reduce__()[1:]",
        ]))  # fmt: skip
    if rng.random() < 0.2:
        lines.append(f"np.random.{rng.choice(BIT_GENERATORS)}(s)")
    return "\n".join([*lines, "s, s.pool"])


def own_sequence(rng):
    """A bit generator with a seed sequence that is written in Python."""
    base = rng.choice(["ISeedSequence", "ISpawnableSeedSequence"])
    words = v.mostly(rng, ["np.arange(n_words, dtype=dtype)", "np.full(n_words, 2**31, dtype)"],
                     ["[1] * n_words", "[-1] * n_words", "np.zeros(n_words)", "1 / 0"], 0.4)  # fmt: skip
    lines = [
        f"class Own(np.random.bit_generator.{base}):",
        f"    def generate_state(self, n_words, dtype=np.uint32):\n        return {words}",
    ]
    if base.startswith("ISp") and rng.random() < 0.9:
        spawned = v.mostly(rng, ["[Own() for _ in range(n_children)]"], ["None", "[3] * n_children"], 0.3)
        lines.append(f"    def spawn(self, n_children):\n        return {spawned}")
    lines.append(f"b = np.random.{rng.choice(BIT_GENERATORS)}(Own())\nx = b.random_raw(3)")
    if rng.random() < 0.3:
        lines.append("c = b.spawn(2)")
    # Its text has an address in it.
    return "\n".join([*lines, "del Own"])


# Bit generators --------------------------------------------------------------


def changed_state(rng, name):
    """Statements that change the dictionary `t`, the state of a bit generator."""
    word = rng.choice(["0", "1", "2**64 - 1", "2**63", "12345"])
    wrong = rng.choice(["-1", "None", "'a'", "1.5", "2**64", "2**128", "2**200", "[1]", "np.float64(3)"])
    if rng.random() < 0.25:
        # The parts that all of them have.
        return v.mostly(rng, ["t['has_uint32'] = 1\nt['uinteger'] = 77", "t['has_uint32'] = np.True_", "t['uinteger'] = np.int8(3)"], [
            f"t['uinteger'] = {wrong}", f"t['has_uint32'] = {wrong}", f"t['bit_generator'] = {v.mostly(rng, BIT_GENERATORS, ['None', '1'])!r}",
            "del t['bit_generator']", "del t['state']", "del t['has_uint32']", "t['state'] = None", "t = list(t.items())", "t = None",
        ], 0.6)  # fmt: skip
    if name.startswith("PCG"):
        part = rng.choice(["state", "inc"])
        value = v.mostly(rng, [f"{word} << {rng.randint(0, 64)}", "np.int64(7)", "True"], [wrong], 0.3)
        return v.mostly(rng, [f"t['state'][{part!r}] = {value}"], [f"del t['state'][{part!r}]"])
    if name == "MT19937":
        key = v.mostly(rng, ["[3] * 624", "range(624)", "(7,) * 625"], ["[5, 6, 7]", "(7,) * 623", "None", "5", "[-1] * 624", "[1.5] * 624"], 0.3)
        position = v.mostly(rng, ["0", "1", "300", "623", "624", "np.int8(5)"], ["None", "1.5", "'a'", "2**40"], 0.3)
        extra = rng.choice(["", ", 1, 0.5", ", 1"])
        return rng.choice([
            f"t['state']['pos'] = {position}",
            f"t['state']['key'][:] = {word} % 2**32",
            f"t['state']['key'] = {key}",
            f"t['state']['key'] = t['state']['key'].astype({rng.choice(['i8', '>u4', 'f8', 'u8', 'O', 'S20'])!r})",
            "t['state']['key'] = t['state']['key'][::-1]",
            f"t = ({v.mostly(rng, ['MT19937'], ['PCG64', 1])!r}, t['state']['key'], {position}{extra})",
            v.mostly(rng, ["t = tuple(t.values())"], ["t = ()", "t = ['MT19937', t['state']['key'], 7]", "t = ('MT19937',)"], 0.6),
        ])  # fmt: skip
    four = v.mostly(rng, ["[1, 2, 3, 4]", f"np.array([1, 2, 3, {word}], 'u8')", "(1, 2, 3, 4, 5)", "np.arange(9)[::2]"],
                    ["[1]", "[2**64, 1, 1, 1]", "[1, 2, 3, -4]", "[1, 2, 3, None]", "[1.5, 2, 3, 4]", "None", "7"], 0.35)  # fmt: skip
    if name == "Philox":
        position = v.mostly(rng, ["0", "1", "3", "4", "np.int8(2)"], ["None", "'a'", "2**40", "1.0"], 0.3)
        return rng.choice([
            f"t['state']['counter'] = {four}", f"t['state']['key'] = {four}", f"t['buffer'] = {four}", f"t['buffer_pos'] = {position}",
            f"t['state'][{rng.choice(['counter', 'key'])!r}][1] = {word}", f"del t[{rng.choice(['buffer', 'buffer_pos'])!r}]",
        ])  # fmt: skip
    return rng.choice([f"t['state']['state'][{rng.randint(0, 3)}] = {word}", f"t['state']['state'] = {four}"])


def bit_generator_step(rng, name):
    """A use of the bit generator `b`."""
    can_jump, can_advance = name != "SFC64", name not in ("SFC64", "MT19937")
    chosen = rng.random()
    if chosen < 0.2:
        if rng.random() < 0.3:
            # Without output, the numbers are drawn nevertheless.
            return f"r = b.random_raw({rng.choice(SIZES)}, output={rng.choice(['False', 'True', '0', 'None'])})"
        return f"r = b.random_raw({size(rng)})"
    if chosen < 0.45:
        return f"t = b.state\n{changed_state(rng, name)}\nb.state = t"
    if chosen < 0.55 and (can_jump or rng.random() < 0.05):
        jumps = v.mostly(rng, ["", "1", "2", "3", "0", "-1", "np.int64(2)", "2**70", "jumps=2"], ["1.5", "None", "'a'"], 0.15)
        return f"j = b.jumped({jumps})"
    if chosen < 0.65 and (can_advance or rng.random() < 0.05):
        delta = ["1", "2", "10**20", "2**128 + 5", "2**256 - 1", "-1", "0", "np.int64(3)", "True", "delta=5"]
        return f"a = b.advance({v.mostly(rng, delta, ['1.5', 'None', repr('a')], 0.15)})"
    if chosen < 0.7:
        return f"c = b.spawn({v.mostly(rng, ['0', '1', '2', 'np.int8(2)'], ['-1', '1.5', 'None', '2**40'], 0.2)})"
    if chosen < 0.72 or (name == "MT19937" and chosen < 0.8):
        return f"b._legacy_seeding({legacy_seed(rng)})\nq = b.seed_seq"
    if chosen < 0.85:
        return rng.choice([
            "import pickle\np = pickle.loads(pickle.dumps(b))\nq = p.seed_seq",
            "import copy\np = copy.deepcopy(b)\nq = copy.copy(b).seed_seq",
            "f = b.__reduce__(), b.__getstate__()",
            f"b.__setstate__({v.mostly(rng, ['b.state', '(b.state, None)'], ['(b.state,)', 'None', '{}', '[b.state, 3]'], 0.4)})\nq = b.seed_seq",
        ])  # fmt: skip
    if chosen < 0.95:
        method = rng.choice(["", ", 'double'", ", 'uint64'"])
        return rng.choice([
            "c = b.ctypes\nn = c.next_uint32(c.state), c.next_uint32(c.state), c.next_uint64(c.state), c.next_double(c.state), c.next_raw(c.state)",
            "c = b.ctypes\nn = c._fields, type(c).__name__, c.state_address == c.state.value, c is b.ctypes, type(c.bit_generator).__name__",
            "m = b.lock.acquire(), b.lock.release(), type(b.lock).__name__, type(b.capsule).__name__, b._ctypes",
            "q = b.seed_seq, repr(b).split(' at ')[0]",
            f"b._benchmark({v.mostly(rng, ['1', '3', '0', '-1'], ['1.5', 'None'])}{v.mostly(rng, [method], [', None', ', 3'])})",
        ])  # fmt: skip
    return rng.choice([
        "b.cffi", "b.other", "b.jumped(1, 2)", "b.random_raw(3, wrong=1)",
        f"b.{rng.choice(['state', 'lock', 'seed_seq', 'ctypes', 'capsule', 'other'])} = {rng.choice(['None', '3', '{}'])}",
    ])  # fmt: skip


def bit_generator_case(rng):
    """Everything that bit generators can do themselves."""
    if rng.random() < 0.01:
        return f"np.random.BitGenerator({v.mostly(rng, ['', '3'], ['wrong=1', '1, 2'])})"
    text = bit_generator(rng, 0.1)
    name = text.split("np.random.")[1].split("(")[0]
    if rng.random() < 0.1:
        text = f"type('Own', (np.random.{name},), {{'__module__': 'own'}})({text.partition('(')[2]}"
    steps = [bit_generator_step(rng, name) for _ in range(rng.randint(1, 3))]
    return "\n".join([f"b = {text}", *steps, "b.random_raw(3)"])


def legacy_seed(rng):
    """A seed for `RandomState` and `np.random.seed`."""
    return v.mostly(rng, [
        "0", "1", "12345", "2**32 - 1", "[1, 2, 3]", "(4,)", "np.array([1, 2], dtype=np.uint64)", "np.array([1, 2], dtype='>i4')",
        "np.array([7])", "np.array(7)", "np.int64(9)", "np.uint8(9)", "True", "range(700)", "np.arange(1000)", "np.arange(10)[::3]",
        "np.array([True, False])", "np.array([1, 2], dtype=object)",
    ], [
        "2**32", "-1", "1.0", "1.5", "'a'", "[]", "[[1, 2]]", "[1, 2**32]", "[1, -1]", "[1.0, 2.0]", "np.array([[1, 2]])",
        "np.array([[1, 2], [3, 4]])", "np.array([])", "np.float32(1)", "np.array(['a'])", "{1}", "2**70", "np.array(1.5)",
        "np.array([2**63], dtype=np.uint64)", "np.array(['1'])", "b'1'", "np.array([1.5, 2])", "np.array(-1)", "[None]",
    ], 0.25)  # fmt: skip


# Distributions ---------------------------------------------------------------


def parameter(rng, kind, shape, odd=0.05):
    """An argument for a parameter: a number or an array that broadcasts to a shape."""

    def number():
        if rng.random() < 0.7:
            return choose(rng, KINDS[kind])
        if kind in POWERS:
            return f"{10 ** rng.uniform(*POWERS[kind]):.4g}"
        low, high = RANGES[kind]
        return str(rng.randint(low, high)) if kind in ("trials", "few") else f"{rng.uniform(low, high):.4g}"

    if rng.random() < odd:
        text = rng.choice(ODD_NUMBERS if kind.startswith("small") else ODD_NUMBERS + HUGE_NUMBERS)
        return rng.choice([text, text, f"[{text}, {number()}]", rng.choice(ODD_OBJECTS)])
    if not shape or rng.random() < 0.3:
        text = number()
        # Large numbers do not fit all types.
        wrapped = [f"np.float32({text})", f"np.float64({text})", f"np.array({text})", f"np.array({text}).astype('i2')", f"[{text}]"]
        return v.mostly(rng, [text], wrapped, 0.3)
    shape = v.broadcastable(rng, shape)
    text = v.nested(rng, shape, number)
    if rng.random() < 0.4 and shape:
        return text
    dtypes = ["i8", "i4", "u1", "i2"] if kind in ("trials", "few") else ["f8", "f8", "f4", ">f8"]
    if "e" not in text and kind not in ("trials", "few"):
        # Large numbers would become infinite, with which NumPy never returns from some functions.
        dtypes.append("f2")
    dtype = v.mostly(rng, dtypes, ["O", "u8", "c16", "?", "S5", "f8"], 0.05)
    return v.laid_out(rng, f"np.array({text}).astype({dtype!r})", shape, 0.4)


def output(rng, dtype, shape):
    """The value of an `out` argument."""
    dtype = "f4" if "4" in dtype or "32" in dtype else "f8"
    array = f"np.zeros({shape}, {dtype!r}{rng.choice(['', '', ', order=' + repr('F')])})"
    return v.mostly(rng, [array], [
        "None", "np.zeros(3, dtype='i8')", "np.zeros(3, dtype='>f8')", "np.zeros(6)[::2]", "readonly(np.zeros(3))", "np.zeros((2, 3)).T",
        "unaligned(np.zeros(3))", "np.ma.zeros(3)", "np.zeros((2, 3), 'f2')", "np.zeros((2, 3)).view(np.matrix)", "np.zeros(4)[::-1]",
    ], 0.2)  # fmt: skip


def distribution(rng, target, table):
    """A call of a method of `target`, one of those in a table."""
    name = rng.choice(list(table))
    # Without a shape, all parameters are numbers.
    shape = v.shape(rng, rng.choice([1, 1, 2, 2, 3]), 3) if rng.random() < 0.5 else ()
    order, given = [], {}
    for entry in filter(None, table[name].split(", ")):
        title, kind = entry.split()
        order.append(title.strip("?"))
        if not title.endswith("?") or rng.random() < 0.7:
            given[order[-1]] = parameter(rng, kind, shape)
    if chosen := size(rng, shape):
        given["size"] = chosen
    order.append("size")
    if table is GENERATOR and name in ("random", "standard_normal", "standard_exponential", "standard_gamma"):
        dtype = v.mostly(rng, ["np.float32", "np.float32", "'f4'", "np.float64", "float", "'d'"],
                         ["None", "'f2'", "'>f4'", "'>f8'", "int", "'x'", "np.longdouble", "3", "np.dtype('f4')"])  # fmt: skip
        if rng.random() < 0.6:
            given["dtype"] = dtype
        if rng.random() < 0.25:
            fits = given.get("size", shape) if rng.random() < 0.8 else rng.choice([(), (3,), (2, 3), (0,)])
            given["out"] = output(rng, given.get("dtype", ""), fits)
        if name == "standard_exponential":
            order.append("method")
            if rng.random() < 0.5:
                given["method"] = v.mostly(rng, ["'zig'", "'inv'"], ["'x'", "None", "3"])
        order += ["dtype", "out"]
    if given and rng.random() < 0.01:
        given.popitem()
    # NumPy crashes if `out` is a number.
    wrong = 0 if "out" in order else 0.02
    return v.call(rng, f"{target}.{name}", " ".join(order), wrong, **given)


def draws(rng, target, table):
    """One draw, or several one after the other, because the first can leave something behind."""
    if rng.random() < 0.7:
        return distribution(rng, target, table)
    calls = [distribution(rng, target, table) for _ in range(rng.randint(2, 3))]
    if rng.random() < 0.3:
        calls = [calls[0]] * 2
    elif target == "r" and rng.random() < 0.3:
        # Both kinds of generators can use the same bit generator.
        calls.insert(1, distribution(rng, "np.random.RandomState(r._bit_generator)", LEGACY))
        calls.insert(1, distribution(rng, "np.random.Generator(r._bit_generator)", GENERATOR))
    return "\n".join(f"x{i} = {call}" for i, call in enumerate(calls))


# Integers --------------------------------------------------------------------

INTEGER_DTYPES = [f"{prefix}{width}" for prefix in ("int", "uint") for width in (8, 16, 32, 64)]


def bounds(rng, dtype):
    """Bounds for random integers of a dtype, as two functions that make numbers."""
    signed, bits = dtype.startswith("i"), 1 if dtype == "bool" else int(dtype.strip("uint"))
    smallest = -(1 << bits - 1) if signed else 0
    largest = (1 << bits - signed) - 1
    low = rng.choice([smallest, 0, -5 if signed else 1, 3 if bits > 1 else 0, largest // 2])
    span = rng.choice([1, 2, 7, 8, 100, 255, 256, 2**16, 2**32 - 1, 2**32, 2**32 + 1, 2**63, 2**64 - 1, largest])

    def lower():
        return max(smallest, low - rng.randint(0, 3))

    def upper():
        return max(low + 1, min(largest + 1, low + span + rng.randint(-1, 1)))

    return lower, upper


def bound(rng, make, shape):
    """A bound: a number or an array."""
    if rng.random() < 0.04:
        return rng.choice([
            "None", "1.5", "'5'", "np.nan", "np.inf", "-1", "2**64", "2**63", "10**30", "[1.9, 2.9]", "[2**64, 1]", "[]", "np.array([])",
            "[[1, 2], [3]]", "1j", "-(2**63) - 1", "[-1, 300]", "np.array(['5', '6'])", "np.array([None, 1])", "-1.5", "[np.nan, 5]",
        ])  # fmt: skip
    if not shape or rng.random() < 0.3:
        value = make()
        return v.mostly(rng, [str(value)], [f"np.array({value})", f"float({value})", f"np.array({value}, dtype=object)", f"[{value}]"], 0.3)
    shape = v.broadcastable(rng, shape)
    text = v.nested(rng, shape, lambda: str(make()))
    return v.laid_out(rng, f"np.array({text}{v.mostly(rng, [''], [', dtype=object', ', dtype=float'], 0.3)})", shape, 0.3)


def integers(rng, target, legacy):
    """`integers`, `randint`, `random_integers` and `bytes`"""
    if rng.random() < 0.05:
        return f"{target}.bytes({v.mostly(rng, ['0', '1', '4', '7', '10', 'np.int64(5)', 'True'], ['-1', '-4', '-5', '1.5', 'None', '2**70'], 0.4)})"
    dtype = rng.choice([*INTEGER_DTYPES, "bool"])
    lower, upper = bounds(rng, dtype)
    shape = v.shape(rng, rng.choice([1, 1, 2]), 3) if rng.random() < 0.5 else ()
    given = {"low": bound(rng, upper, shape)}
    if rng.random() < 0.85:
        given = {"low": bound(rng, lower, shape), "high": bound(rng, upper, shape)}
    if chosen := size(rng, shape):
        given["size"] = chosen
    if legacy and rng.random() < 0.08:
        return v.call(rng, f"{target}.random_integers", "low high size", **given)
    if dtype != "int64" or rng.random() < 0.5:
        # These two are also types of results.
        python_type = {"int64": "int", "bool": "bool"}.get(dtype, repr(dtype))
        other = ["int", "bool", "float", "None", "'>i4'", "'>u8'", "'<i2'", "'f4'", "'q'", "'l'", "np.dtype('u4')", "'M8[s]'", "'x'", "'i4,i4'", "np.integer"]
        given["dtype"] = v.mostly(rng, [f"np.{dtype}", repr(dtype), python_type], other, 0.08)
    if not legacy and rng.random() < 0.35:
        given["endpoint"] = v.mostly(rng, ["True", "True", "False"], ["1", "None", "[]", "np.array([1, 2])"])
    return v.call(rng, f"{target}.{'randint' if legacy else 'integers'}", "low high size dtype endpoint", **given)


# Samples from a population ---------------------------------------------------


def population(rng, shape):
    """An array or a sequence. The numbers in it differ, so that their order can be seen."""
    n = 1
    for length in shape:
        n *= length
    chosen = rng.random()
    if chosen < 0.5:
        dtype = rng.choice(["i8", "i4", "u1", "f8", "f4", "c16", ">i4", "i2", "f2", "S3", "U2", "m8[s]", "O"])
        return v.laid_out(rng, f"np.arange({n}).reshape({shape}).astype({dtype!r})", shape, 0.7)
    if chosen < 0.65:
        return v.laid_out(rng, f"np.array([(i, i / 2, 'abc'[i % 3]) for i in range({n})], 'u1,f8,S2').reshape({shape})", shape, 0.5)
    if chosen < 0.8:
        return f"np.array([None, 'a', 2.5, [1], (2,), 7, 10**30, {{}}] * 20, dtype=object)[:{n}].reshape({shape})"
    if len(shape) == 1:
        return rng.choice([
            f"list(range({n}))", f"tuple(range({n}))", f"list('abcdefghijklmnopqrstuvwxyz')[:{n}]", f"range({n})", f"[[i, i] for i in range({n})]",
            f"np.ma.array(range({n}), mask=[i % 2 for i in range({n})])", f"np.arange({n}).view(np.recarray)", f"bytearray(range({n}))",
            f"[1, 'a', None][:{n}]", f"[np.arange(i) for i in range({n})]", f"np.array(['a', 'bcd', 'long text ' * 5] * 9, dtype='T')[:{n}]",
            f"type('Items', (list,), {{}})(range({n}))", f"__import__('collections').deque(range({n}))",
        ])  # fmt: skip
    return rng.choice([f"np.arange({n}).reshape({shape}).tolist()", f"np.ma.arange({n}).reshape({shape})", f"np.zeros({shape}, 'V3')"])


ODD_POPULATIONS = ["'abc'", "None", "3.5", "{1, 2, 3}", "{0: 1, 1: 0}", "b'abc'", "object", "-3", "[]", "np.array(5)", "np.array(5.5)",
                   "iter([1])", "0", "True", "memoryview(bytearray(b'abcd'))", "(1, 2)", "[[1], [2, 3]]", "10**30", "np.uint8(7)"]  # fmt: skip


def probabilities(rng, n):
    """A list of probabilities for `n` items, most of the time a correct one."""
    if rng.random() < 0.1:
        return rng.choice([
            "[0.5, 0.5]", "[1.0]", "[0.5, 0.6]", "[np.nan, 1.0]", "[-0.5, 1.5]", "[[0.5, 0.5]]", "0.5", "[]", "['a', 'b']", "[0.1] * 10",
            f"np.full({n}, 1 / max({n}, 1), 'f4')", f"np.full({n}, 1 / max({n}, 1), 'f2')", f"[1 / max({n}, 1)] * {n}",
        ])  # fmt: skip
    weights = [rng.choice([0, 0, 1, 2, 3, 5]) for _ in range(n - 1)] + [1] * (n > 0)
    text = f"[{', '.join(f'{w}/{sum(weights)}' for w in weights)}]"
    return text if rng.random() < 0.6 else v.laid_out(rng, f"np.array({text})", (n,), 0.4)


def choice(rng, target, legacy):
    ndim = 1 if legacy and rng.random() < 0.95 else rng.choice([1, 1, 2, 3])
    shape = v.shape(rng, ndim, 5)
    axis = rng.randrange(-ndim, ndim) if not legacy and rng.random() < 0.5 else 0
    length, items = shape[axis], population(rng, shape)
    given = {}
    chosen = rng.random()
    if chosen < 0.35:
        length = rng.choice([1, 2, 5, 10, 20])
        items, axis = v.mostly(rng, [str(length)], [f"np.int8({length})", f"np.array({length})"]), 0
    elif chosen < 0.4:
        items = rng.choice(ODD_POPULATIONS)
    if axis or rng.random() < 0.05:
        given["axis"] = v.mostly(rng, [str(axis)], ["None", "3", "-4", "1.0", "'0'", "np.int64(0)", "np.array(0)", "True"], 0.05)
    if drawn := size(rng):
        given["size"] = drawn
    if rng.random() < 0.45:
        given["replace"] = v.mostly(rng, ["False", "False", "True"], ["0", "1", "None", "np.False_", "[]", "np.array([1, 2])"])
        # Without replacement only so many can be drawn.
        if given["replace"] == "False" and rng.random() < 0.9:
            given["size"] = v.mostly(rng, [str(rng.randint(0, length))], [f"({length}, 1)", "(1, 1)"], 0.2)
    if rng.random() < 0.35:
        given["p"] = probabilities(rng, length)
    if chosen > 0.98:
        # Small samples from large populations are drawn in another way.
        items = rng.choice(["10001", "12000", "20000"])
        given = {"size": rng.choice(["150", "300", "700", "3000", items]), "replace": "False"}
    if not legacy and rng.random() < 0.3:
        given["shuffle"] = v.mostly(rng, ["False", "True"], ["0", "None", "[]", "np.True_"])
    return v.call(rng, f"{target}.choice", "a size replace p axis shuffle", a=items, **given)


def shuffling(rng, target, legacy):
    """`shuffle`, `permutation` and `permuted`"""
    shape = v.shape(rng, rng.choice([1, 1, 2, 2, 3]), 5)
    items = v.mostly(rng, [population(rng, shape)], ODD_POPULATIONS, 0.07)
    if rng.random() < 0.05:
        items = v.overlapping(rng, shape)
    name = rng.choice(["shuffle", "permutation"] + ["permuted"] * (not legacy))
    given = {}
    if name == "permutation" and rng.random() < 0.2:
        items = v.mostly(rng, ["5", "0", "10", "np.int64(4)", "np.uint8(6)", "300"], ["-2", "True", "np.int16(-5)", "2.0"], 0.2)
    elif not legacy and rng.random() < 0.6:
        # Lists and other sequences have only one axis.
        axis = v.axis(rng, len(shape), none=0.05, several=0.02, wrong=0.03) if "np." in items else "0"
        given["axis"] = v.mostly(rng, [axis], ["1.0", "'0'", "np.int64(0)", "np.array(0)", "True"], 0.03)
    if name == "permuted" and rng.random() < 0.3:
        given["out"] = v.mostly(rng, ["x", "x.copy()", "np.empty_like(x)"], ["np.zeros(x.shape)", "np.zeros(3)", "None", "[1]", "x.T", "x[::-1]", "readonly(x)"], 0.3)  # fmt: skip
    order = "x" if name == "permuted" else "x axis"
    return f"x = {items}\n{v.call(rng, f'{target}.{name}', order, x='x', **given)}"


# Vectors ---------------------------------------------------------------------


def vectors(rng, target, legacy):
    """Distributions whose parameters are vectors or matrices."""
    name = rng.choice(["multinomial", "dirichlet", "multivariate_normal"] + ["multivariate_hypergeometric"] * (not legacy))
    n = rng.choice([1, 2, 2, 3, 3, 4, 0, 7])
    given = {}
    if chosen := size(rng):
        given["size"] = chosen
    if name == "multinomial":
        trials, pvals = choose(rng, KINDS["trials"]), probabilities(rng, n)
        if not legacy and rng.random() < 0.5:
            # Both can have more dimensions, which are broadcast together with the size.
            shape = v.shape(rng, rng.choice([1, 1, 2]), 3)
            trials = parameter(rng, "trials", shape)
            if len(shape) == 1:
                pvals = f"[{', '.join([pvals] * shape[0])}]"
            given = {"size": str(shape)} if rng.random() < 0.3 else {}
        elif rng.random() < 0.1:
            trials = parameter(rng, "trials", (), 0.6)
        return v.call(rng, f"{target}.multinomial", "n pvals size", n=trials, pvals=pvals, **given)
    if name == "dirichlet":
        small = "0.01 0.05 0.0 1e-5 1e-300" if rng.random() < 0.3 else KINDS["positive"]
        alpha = f"[{', '.join(choose(rng, small) for _ in range(n))}]"
        if rng.random() < 0.3:
            alpha = v.laid_out(rng, f"np.array({alpha}, dtype={rng.choice(['f8', 'f4', '>f8'])!r})", (n,), 0.4)
        wrong = ["[0, 0]", "[1, -1]", "[np.nan, 1]", "[np.inf, 1]", "[[1, 2]]", "3", "None", "'ab'", "[1, None]", "[-0.0, 1]", "{1: 2}"]
        return v.call(rng, f"{target}.dirichlet", "alpha size", alpha=v.mostly(rng, [alpha], wrong), **given)
    if name == "multivariate_hypergeometric":
        colors = [rng.randint(0, rng.choice([2, 9, 50])) for _ in range(n)]
        sample = v.mostly(rng, [str(rng.randint(0, sum(colors)))], ["-1", "1.0", "None", "2**63", "np.int64(1)", "1000", "'a'", "True"])
        wrong = ["[1, -1]", "[1.0, 2.0]", "[[1, 2]]", "5", "[2**63, 1]", "[2**62, 2**62]", "[10**9, 5]", "['a']", "[]", "[True, False]", "None"]
        if rng.random() < 0.6:
            given["method"] = v.mostly(rng, ["'count'", "'marginals'"], ["'x'", "None"])
        colors = v.mostly(rng, [str(colors), f"np.array({colors}, 'i4')[::-1]"], wrong)
        return v.call(rng, f"{target}.multivariate_hypergeometric", "colors nsample size method", colors=colors, nsample=sample, **given)
    return normal_vectors(rng, target, legacy, n, given)


def normal_vectors(rng, target, legacy, n, given):
    """`multivariate_normal`

    LAPACK only gives the same bits for diagonal matrices. Others must have eigenvalues that
    differ a lot. Otherwise, the eigenvectors depend on how numbers are rounded.
    """
    mean = str([rng.randint(-3, 3) for _ in range(n)])
    diagonal = rng.random() < 0.6
    variances = [1, 4, 0.25, 9, 16, 2, 0.5]
    variances = rng.choices(variances, k=n) if diagonal else rng.sample(variances, n)
    rows = [[variances[i] if i == j else 0 for j in range(n)] for i in range(n)]
    if not diagonal:
        for i in range(n):
            for j in range(i):
                rows[i][j] = rows[j][i] = rng.choice([-7, -5, -3, 2, 3, 5, 6]) / 128
    wrong = ["[[1, 2], [3, 4]]", "[[1, 0], [0, -1]]", "[[1, 2, 3]]", "[1, 2]", "[[1, 0], [0, 1j]]", "3", "[[np.nan]]", "[[0, 0], [0, 0]]"]
    given["cov"] = v.mostly(rng, [str(rows)], wrong)
    given["mean"] = v.mostly(rng, [mean], ["[1j, 2]", "3", "[[1, 2]]", "[1, 2, 3]", "['a', 'b']", "[]", "[np.nan, 0]"], 0.05)
    if rng.random() < 0.4:
        given["check_valid"] = v.mostly(rng, ["'warn'", "'raise'", "'ignore'"], ["'x'", "None", "[]"])
    if rng.random() < 0.1:
        given["tol"] = rng.choice(["1e-8", "1", "0", "'a'"])
    if not legacy and rng.random() < 0.6:
        given["method"] = v.mostly(rng, ["'svd'", "'eigh'", "'cholesky'", "'cholesky'"], ["'x'", "None", "[]"])
    text = v.call(rng, f"{target}.multivariate_normal", "mean cov size check_valid tol", **given)
    return text if diagonal and given["cov"] == str(rows) else f"np.round({text}, 6)"


# Generators as objects -------------------------------------------------------


def generator_case(rng):
    """What `Generator` and `default_rng` do besides drawing."""
    draw = rng.choice(["integers(100, dtype=np.uint8)", "normal(size=2)", "random(3, dtype=np.float32)", "integers(10, size=3)"])
    r = f"r = {generator(rng)}\nr.random(dtype=np.float32)\n"
    replaced = rng.choice(["bit_generator", "_bit_generator", "random", "other"])
    return rng.choice([
        f"{r}c = r.spawn({v.mostly(rng, ['2', '1', '0', 'np.int64(2)'], ['-1', '1.5', 'None', '2**40'], 0.2)})\n[x.{draw} for x in c]",
        f"{r}import pickle\nc = pickle.loads(pickle.dumps(r))\nc.{draw}, r.{draw}",
        f"{r}import copy\nc = copy.deepcopy(r)\nc.{draw}, r.{draw}, copy.copy(r).{draw}",
        f"{r}str(r), repr(r).split(' at ')[0], r.__reduce__(), r.__getstate__(), r._poisson_lam_max",
        f"{r}r.__setstate__({rng.choice(['r.bit_generator.state', 'None', '{}'])})",
        f"{r}r.bit_generator, r._bit_generator is r.bit_generator, np.random.default_rng(r) is r",
        # NumPy goes on to use the old bit generator, and does not keep it alive.
        f"{r}b = r.bit_generator\nr.{replaced} = np.random.SFC64(3)\nr.{draw}",
        f"c = np.random.default_rng({seed(rng, 0.2)})\nc.{draw}",
        f"b = {bit_generator(rng)}\nc = np.random.default_rng(b)\nc.{draw}, c.bit_generator is b",
        f"c = np.random.default_rng(np.random.RandomState({legacy_seed(rng)}))\nc.{draw}",
        f"np.random.{v.mostly(rng, ['Generator(np.random.PCG64(3))'], ['Generator(None)', 'Generator(np.random.PCG64)', 'Generator()'], 0.5)}",
        f"class R(np.random.Generator):\n    pass\nr = R({bit_generator(rng)})\nstr(r), type(r.spawn(1)[0]).__name__, r.{draw}",
    ])  # fmt: skip


def changed_legacy_state(rng):
    """Statements that change `t`, the result of `get_state`."""
    wrong = rng.choice(["None", "'a'", "1.5", "2**40", "[1]", "-1"])
    if rng.random() < 0.5:
        # A tuple.
        return "t = list(r.get_state())\n" + v.mostly(rng, [
            "t = tuple(t)", "t = t[:3]", "t = t[:4]", "t[2] = 3\nt[3:] = [1, 0.5]", "t += [1]", "t[3:] = [np.int8(1), np.float32(0.1)]",
        ], [
            f"t[{rng.randint(0, 4)}] = {wrong}", "t = t[:2]", "t = []", "t[1] = t[1][:5]", "t[1] = t[1].astype(float)", "t[0] = 'PCG64'",
        ], 0.3)  # fmt: skip
    return "t = r.get_state(legacy=False)\n" + v.mostly(rng, [
        "t['gauss'] = 0.25\nt['has_gauss'] = 1", "del t['gauss']", "t['has_gauss'] = True",
    ], [
        f"t['gauss'] = {wrong}", f"t['has_gauss'] = {wrong}", "del t['state']", "t['state'] = None", "t = None", "t = 'state'",
        "del t['bit_generator']", "t['bit_generator'] = 'SFC64'", "t = t.items()",
    ], 0.4)  # fmt: skip


def random_state_case(rng):
    """What `RandomState` does besides drawing, and the functions of the module."""
    draw = rng.choice(["randint(100, size=3)", "normal(size=3)", "standard_normal()", "rand(2)"])
    r = f"r = {random_state(rng)}\nr.standard_normal()\n"
    shape = ", ".join(v.mostly(rng, ["1", "2", "3", "0", "np.int8(2)"], ["None", "-1", "1.5", "(2, 3)"]) for _ in range(rng.randint(0, 3)))
    swapped = (
        f"old = np.random.get_bit_generator()\ntry:\n    np.random.set_bit_generator({bit_generator(rng)})\n"
        f"    np.random.seed({v.mostly(rng, ['3', '[1, 2]'], ['-1', repr('a')], 0.2)})\n    x = np.random.{draw}, np.random.get_state(legacy=False)\n"
        "finally:\n    np.random.set_bit_generator(old)\ndel old"
    )
    return rng.choice([
        f"r = np.random.RandomState({legacy_seed(rng)})\nr.{draw}",
        f"{r}r.seed({legacy_seed(rng)})\nr.{draw}",
        f"np.random.seed({legacy_seed(rng)})\nnp.random.{draw}, np.random.get_state()",
        f"{r}{changed_legacy_state(rng)}\nr.set_state(t)\nr.{draw}",
        f"{r}r.get_state({rng.choice(['', 'True', 'False', 'legacy=False', 'None', '1'])})",
        f"{r}import pickle\nc = pickle.loads(pickle.dumps(r))\nc.{draw}, r.{draw}",
        f"{r}import copy\nc = copy.deepcopy(r)\nc.{draw}, r.{draw}",
        f"{r}str(r), repr(r).split(' at ')[0], r.__reduce__(), r.__getstate__(), r._poisson_lam_max",
        f"{r}r.__setstate__({v.mostly(rng, ['r.get_state()'], ['3', 'None', '{}'], 0.3)})",
        f"{r}r.{rng.choice(['rand', 'randn'])}({shape})",
        f"np.random.{rng.choice(['rand', 'randn'])}({shape})",
        f"np.random.{rng.choice(['ranf', 'sample', 'random', 'random_sample'])}({size(rng) or ''}), np.random.get_state()",
        f"np.random.RandomState({v.mostly(rng, ['np.random.PCG64(3)'], ['np.random.PCG64', 'np.random.default_rng(3)', 'object()'], 0.5)})",
        f"class R(np.random.RandomState):\n    pass\nr = R({legacy_seed(rng)})\nstr(r), r.{draw}",
        swapped,
        description(rng),
    ])  # fmt: skip


def description(rng):
    """What functions and classes say about themselves."""
    owner = rng.choice(["np.random.Generator", "np.random.RandomState", "np.random", "np.random.PCG64", "np.random.SeedSequence", "np.random.Philox"])
    names = {
        "np.random.Generator": [*GENERATOR, "integers", "choice", "spawn", "permuted", "multinomial", "bit_generator"],
        "np.random.RandomState": [*LEGACY, "randint", "choice", "seed", "rand", "get_state", "shuffle"],
        "np.random": [*SHARED, "default_rng", "seed", "Generator", "RandomState", "SeedSequence", "ranf", "PCG64", "set_bit_generator"],
        "np.random.SeedSequence": ["spawn", "__init__", "state", "pool"],
    }.get(owner, ["state", "jumped", "advance", "random_raw", "spawn", "lock", "ctypes", "seed_seq", "__init__"])
    text = f"{owner}.{rng.choice(names)}"
    return rng.choice([
        f"[getattr({text}, a, 'nothing') for a in ('__name__', '__qualname__', '__module__', '__doc__', '__defaults__', '__kwdefaults__')]",
        f"import inspect\nstr(inspect.signature({text}))",
    ])


def case(rng):
    legacy = rng.random() < 0.45
    start = f"r = {random_state(rng) if legacy else generator(rng)}\n"
    target, table = "r", LEGACY if legacy else GENERATOR
    if legacy and rng.random() < 0.15:
        start, target, table = "", "np.random", MODULE
    make = rng.choices(
        [
            lambda: start + draws(rng, target, table),
            lambda: start + integers(rng, target, legacy),
            lambda: start + choice(rng, target, legacy),
            lambda: start + shuffling(rng, target, legacy),
            lambda: start + vectors(rng, target, legacy),
            lambda: sequence_case(rng),
            lambda: bit_generator_case(rng),
            lambda: random_state_case(rng) if legacy else generator_case(rng),
        ],
        [35, 15, 10, 10, 10, 6, 10, 8],
    )[0]
    return make()
