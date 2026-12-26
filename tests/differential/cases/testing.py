"""Differences that the generator for `np.testing` found."""

CASES = [
    # A matrix makes views with other dimensions of its fields
    "x = np.array([[1.0]], [('x', 'i', 2)])\ny = np.matrix(x)\nnp.testing.assert_equal(x, y)",
    "y = np.matrix(np.zeros((2, 1), [('x', 'i', (2, 1))]))\ny == y",
]
