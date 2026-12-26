"""Products, einsum, linear algebra, Fourier transforms and polynomials.

Each of them has a file of its own, which can be fuzzed alone, too.
"""

from areas import einsum, fft, linalg, polynomials, products

AREAS = [(products, 30), (einsum, 20), (linalg, 20), (fft, 15), (polynomials, 25)]


def case(rng):
    modules, weights = zip(*AREAS)
    return rng.choices(modules, weights)[0].case(rng)
