"""Products, einsum, linear algebra, Fourier transforms and polynomials.

Each of them has a file of its own, which can be fuzzed alone, too. A few of their cases run
inside of ``np.errstate`` here.
"""

import ast

from areas import einsum, fft, linalg, polynomials, products

AREAS = [(products, 30), (einsum, 20), (linalg, 20), (fft, 15), (polynomials, 25)]


def inside_errstate(rng, text):
    """The same code, but floating-point errors raise, or are printed or ignored."""
    kinds = ["divide", "over", "invalid"]
    if "2.0 ** " in text:
        # Which operation on the smallest numbers underflows depends on OpenBLAS's kernel.
        chosen = rng.sample(kinds, rng.choice([1, 2, 3]))
    elif rng.random() < 0.7:
        chosen = rng.sample([*kinds, "under"], rng.choice([1, 1, 2, 3]))
    else:
        chosen = ["all"]
    modes = ", ".join(f"{kind}={rng.choice(['raise', 'raise', 'raise', 'print', 'ignore', 'warn'])!r}" for kind in chosen)
    code, _, comment = text.partition("  # ")
    lines = code.split("\n")
    last = ast.parse(code).body[-1]
    result = ""
    if isinstance(last, ast.Expr):
        lines[last.lineno - 1] = f"result = {lines[last.lineno - 1]}"
        result = "result"
    body = "\n".join(f"    {line}" for line in lines)
    return f"with np.errstate({modes}):\n{body}\n{result}" + (f"  # {comment}" if comment else "")


def case(rng):
    modules, weights = zip(*AREAS)
    text = rng.choices(modules, weights)[0].case(rng)
    return inside_errstate(rng, text) if rng.random() < 0.05 else text


def errors(rng):
    """Only cases inside of ``np.errstate``, for ``fuzz algebra.errors``."""
    modules, weights = zip(*AREAS)
    return inside_errstate(rng, rng.choices(modules, weights)[0].case(rng))
