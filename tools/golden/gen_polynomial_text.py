"""Golden cases for the texts of series of all six bases: `str`, `format`, `repr` and LaTeX."""

import itertools

import polynomial_cases as cases
from golden import *  # must come before numpy
import numpy as np
from numpy import polynomial

nan, inf = np.nan, np.inf
CLASSES = list(cases.CLASS.values())


def make(name, coef, domain=None, window=None, symbol="x"):
    cls = getattr(polynomial, name)
    interval = lambda v: np.array(cls.domain) if v is None else np.asarray(v)
    return (name, np.asarray(coef), interval(domain), interval(window), symbol)


def printed(function):
    """The function of a series, called with the print options that the keyword arguments name."""

    def call(p, *args, **options):
        p = cases.series(p)
        with np.printoptions(**options):
            return function(p, *args)

    return call


def with_default(style, p):
    """`str` and `format` without specification under a default style."""
    polynomial.set_default_printstyle(style)
    try:
        p = cases.series(p)
        return (str(p), format(p), f"{p}")
    finally:
        polynomial.set_default_printstyle("unicode")


TEXTS = {
    "format": printed(format),
    "repr": printed(repr),
    "latex": printed(lambda p: p._repr_latex_()),
}


def all_texts(g, p, **options):
    g.case("format", TEXTS["format"], p, "ascii", **options)
    g.case("format", TEXTS["format"], p, "unicode", **options)
    if p[1].dtype.char not in "gG":
        # In the port `longdouble` has the name `float64`.
        g.case("repr", TEXTS["repr"], p, **options)
    g.case("latex", TEXTS["latex"], p, **options)


g = Golden("polynomial", "polynomial_text", duplicates="skip")
rng = np.random.default_rng(11)

# --- the cases of test_printing.py ---------------------------------------------

coefs = [
    [1, 2, 3], [-1, 0, 3, -1], np.arange(12), [0, 1], [1, 2, 0, -1],
    [12345678, 12345678, 12345678, 12345678, 123], [12345678, 12345678, 12345678, 12345678, 1234],
    [12345678, 12345678, 12345678, 12345678, 1, 12345678],
    [12345678, 12345678, 12345678, 12345678.12, 1, 12345678],
    [1j, 1 + 1j, -2 + 2j, 3 + 0j], [1 / 2, 1 / 7, 1 / 7 * 10**8, 1 / 7 * 10**9], [nan, inf], [1 / 2],
]
for name, c in itertools.product(CLASSES, coefs):
    all_texts(g, make(name, c))
for name in CLASSES:
    for symbol in ["z", "λ_1", "lambda"]:
        for domain in [None, [-2, 0], [-0.5, 0.5], [-1, 0], [1, 2]]:
            all_texts(g, make(name, [1, 2, 3], domain, symbol=symbol))
wide = make("Polynomial", [0, 10, 200, 3000, 40000, 500000, 600000, 70000, 8000, 900])
for width in [75, 45, 132, 20, 1, 0, -5, 10**6]:
    all_texts(g, wide, linewidth=width)
for precision in range(8):
    c = [1.23456789 * 10**-i for i in range(precision // 2 + 3)]
    for name in ["Polynomial", "HermiteE"]:
        all_texts(g, make(name, c), precision=precision)
for name in ["Polynomial", "Chebyshev"]:
    p = make(name, coefs[10], [0, 3])
    for options in [{"precision": 3}, {"floatmode": "fixed"}, {"floatmode": "fixed", "precision": 4},
                    {"sign": "+"}, {"sign": " "}, {"suppress": True}, {"floatmode": "maxprec_equal"},
                    {"legacy": "1.13"}, {"legacy": "1.25"}, {"precision": 0}, {"precision": 17}]:
        all_texts(g, p, **options)
    all_texts(g, make(name, [nan, inf, -inf, -nan]), nanstr="NAN", infstr="INF")

# --- kinds of numbers ----------------------------------------------------------

special = [
    [nan, nan, -inf, -0.0], [0.0, -0.0, 0], [2.5], [-2.5, -1e-9, -1e9], [1e-5, 1e-4, 1e8, 99999999.0, 1e16],
    [5e-324, 1.7976931348623157e308, 1e100], [complex(1, nan), complex(nan, 1), complex(0, -1), -0j, 0j],
    [0, complex(1, nan), complex(0, nan), complex(-1, nan), complex(inf, nan), complex(nan, nan), complex(-0.0, 1)],
    np.complex64([0, complex(1, nan), complex(0, nan), -1j, 1j]), [complex(0, 0), complex(-0.0, 5), complex(1e10, 1e-10), complex(0, inf), complex(-inf, 0)],
    np.float16([0.1, -0.2, 1000, 6e4]), np.float32([0.1, -1 / 3, 1e8, 1e-8]), np.complex64([0.1j, 1 / 3, -1]),
    np.longdouble([0.1, -0.25, 1e10]), np.clongdouble([1j, -0.25]), np.array([1, 2], ">f8"),
    np.uint8([200, 1]), np.zeros(4), np.ones(30), -np.ones(101),
]
for name, c in itertools.product(["Polynomial", "Chebyshev", "Laguerre"], special):
    all_texts(g, make(name, c))
all_texts(g, make("Polynomial", np.arange(1100.0)))
all_texts(g, make("Legendre", np.arange(40.0)), threshold=5, edgeitems=2)

# --- domains and windows -------------------------------------------------------

intervals = [None, [0, 1], [-1, 1.0], [1, -1], [-4, 4], [-0.25, 0.25], [1, 3], [1e-9, 2e-9], [1e9, 2e9], [1, 1],
             [0, 0], [1j, 2], [nan, 1], [0, inf], np.float32([0, 0.3]), np.float16([0.1, 3]), np.complex64([0, 1j])]
for name in ["Polynomial", "Hermite"]:
    for domain, window in itertools.product(intervals, [None, [0, 1], [-3, 5.5], np.float32([0.1, 1])]):
        all_texts(g, make(name, [1.5, -2, 3], domain, window))
    for options in [{"precision": 2}, {"sign": "+"}, {"floatmode": "fixed", "precision": 3}, {"linewidth": 30}]:
        all_texts(g, make(name, np.linspace(-1, 1, 9), [1 / 3, 7], symbol="t"), **options)

# --- specifications ------------------------------------------------------------

for name in CLASSES:
    for spec in [".2f", "Ascii", "ascii ", "utf-8", "s"]:
        g.case("format", TEXTS["format"], make(name, [1, 2]), spec)

# --- random series -------------------------------------------------------------

for _ in range(250):
    n = int(rng.integers(1, 20))
    c = rng.normal(size=n) * 10.0 ** rng.integers(-6, 11, n)
    how = rng.integers(0, 5)
    if how == 1:
        c = c.round(2)
    elif how == 2:
        c = c.astype("f")
    elif how == 3:
        c = c + 1j * rng.normal(size=n).round(int(rng.integers(0, 5)))
    c[rng.random(n) < 0.15] = 0
    domain = None if rng.random() < 0.3 else rng.normal(size=2).round(int(rng.integers(0, 4)))
    options = {}
    if rng.random() < 0.7:
        options["linewidth"] = int(rng.integers(1, 200))
    if rng.random() < 0.5:
        options["precision"] = int(rng.integers(0, 12))
    if rng.random() < 0.2:
        options["floatmode"] = str(rng.choice(["fixed", "unique", "maxprec"]))
    p = make(str(rng.choice(CLASSES)), c, domain, symbol=str(rng.choice(["x", "zeta", "µ"])))
    all_texts(g, p, **options)

# --- the default style ---------------------------------------------------------

for style in ["ascii", "unicode", "", "Unicode", "invalid_input"]:
    for name in CLASSES:
        g.case("default", with_default, style, make(name, [1, 2, -3], [0, 1]))
g.save()

# --- objects -------------------------------------------------------------------

g = Golden("polynomial", "polynomial_text_objects", duplicates="skip")


def objects(*values):
    a = np.empty(len(values), object)
    a[:] = values
    return a


many = [
    objects(1, 2, -3), objects(1.5, -2, 0.0, 1e9), objects(1j, 1 + 1j, -2 + 2j, 3 + 0j), objects(10**30, -(10**30), 0),
    objects(True, False, True), objects(1, 2, "f"), objects("f", "g h", "a\nb", 2, 3), objects(1, 2, [3, 4], (5, 6)),
    objects(1, None, b"a"), objects(nan, -inf, inf, nan), objects(0.1), objects(-0.0, 0, 0j, False),
]
for name, c in itertools.product(["Polynomial", "Chebyshev"], many):
    for domain in [None, [-1, 0]]:
        all_texts(g, make(name, c, domain))
        all_texts(g, make(name, c, domain), linewidth=12)
g.save()
