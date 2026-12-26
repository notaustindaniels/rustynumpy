"""Golden cases for the functions and the class of `numpy.polynomial.polynomial`.

See `polynomial_cases.py` for the cases that all bases have. This adds `polyvalfromroots`, which only
exists for powers.
"""

import itertools

import polynomial_cases as cases
from golden import *  # must come before numpy
import numpy as np
from numpy.polynomial import polynomial

nan, inf = np.nan, np.inf

cases.record_functions("polynomial_functions", polynomial)
cases.record_random("polynomial_random", polynomial, seed=20260101)
cases.record_fits("polynomial_fits", polynomial)
cases.record_series("polynomial_series", polynomial, others=["Chebyshev"])
cases.record_series_fits("polynomial_series_fits", polynomial)
cases.record_objects("polynomial_objects", polynomial, others=["Chebyshev"])

g = Golden("polynomial", "polynomial_valfromroots", duplicates="skip")
rng = np.random.default_rng(1)
roots = [[], [1], [1, 2], [0.5, -0.5, 2.0], [1j, 2], np.float32([0.1, 0.2]), np.arange(1, 7).reshape(3, 2),
         np.arange(10.0).reshape(2, 5), np.zeros((0, 2)), np.ones((3, 0)), 3, [nan, inf], [True, False],
         np.float16([1, 2]), np.array(["a"]), rng.normal(size=(4, 3)), np.array([1, 2], "O")[:0]]
points = [2, 0.5, 1j, np.float32(0.5), [1, 2], (0.5, 1.5), np.arange(3), np.arange(5.0), np.arange(6.0).reshape(3, 2),
          np.float32([0.1, 0.2]), [], np.zeros((2, 0)), nan, [inf, 1e200], np.arange(-3, 2), np.ones((2, 2, 2)), True]
for r, x in itertools.product(roots, points):
    if getattr(r, "dtype", None) == object or (x is True and cases.is_text(r)):
        # Without objects; and Python's bool has another name in an error message.
        continue
    for kwargs in [{}, {"tensor": False}, {"tensor": True}]:
        g.case("valfromroots", polynomial.polyvalfromroots, x, r, **kwargs)
g.save()
