"""Arrays with masks that the generators for functions of masked arrays share."""

import golden  # noqa: F401
import numpy as np

GRID = np.array([[3.0, 2, 1], [6, 5, 4]])
GRID_MASK = np.array([[0, 1, 0], [0, 0, 0]], bool)
COLUMN_MASK = np.array([[0, 1, 1], [0, 1, 0]], bool)
X = dict(mask=GRID_MASK, fill_value=9)
FLOATS = np.array([1.5, -2.0, 0.0, np.inf, np.nan, -0.0, 0.25, -np.inf])
FLOATS_MASK = np.arange(8) % 3 == 1
INTS = np.array([5, -3, 0, 7, 2])
INTS_MASK = np.array([0, 1, 0, 0, 1], bool)
COMPLEX = np.array([1 + 2j, -1j, 0, 3 - 4j])
COMPLEX_MASK = np.array([0, 1, 0, 0], bool)
AB = np.array([(1, 2.5), (3, 4.5), (1, 2.5)], "i4,f8")
AB_MASK = np.array([(0, 1), (0, 0), (1, 1)], "?,?")

# The arrays that most functions are applied to.
ARRAYS = [
    (GRID, X),
    (GRID, dict(X, hard_mask=True, mask=COLUMN_MASK)),
    (GRID, dict(fill_value=9)),
    (GRID, dict(mask=np.zeros((2, 3), bool))),
    (np.asfortranarray(GRID), X),
    (GRID, dict(mask=True)),
    (INTS, dict(mask=INTS_MASK, fill_value=-1)),
    (INTS, {}),
    (INTS.astype("i1"), dict(mask=INTS_MASK)),
    (INTS.astype("u2"), dict(mask=INTS_MASK)),
    (GRID.astype("f4"), dict(mask=COLUMN_MASK)),
    (GRID.astype("f2"), dict(mask=COLUMN_MASK, fill_value=2)),
    (GRID.astype("f2"), dict(fill_value=2, hard_mask=True)),
    (FLOATS, dict(mask=FLOATS_MASK)),
    (FLOATS, {}),
    (COMPLEX, dict(mask=COMPLEX_MASK, fill_value=1 + 1j)),
    (COMPLEX, dict(hard_mask=True)),
    (np.array([True, False, True]), dict(mask=np.array([0, 0, 1], bool))),
    (np.array([True, False, True]), {}),
    (np.array(3.0), dict(mask=False)),
    (np.array(3.0), dict(mask=True, fill_value=4)),
    (np.array(3), {}),
    (np.zeros((0, 3)), {}),
    (np.zeros((0, 3)), dict(mask=np.zeros((0, 3), bool))),
    (np.arange(8.0).reshape(2, 2, 2), dict(mask=np.arange(8).reshape(2, 2, 2) % 3 == 0)),
]
TEXT = (np.array(["b", "a", "c"]), dict(mask=np.array([0, 1, 0], bool)))
RECORDS = (AB, dict(mask=AB_MASK))
