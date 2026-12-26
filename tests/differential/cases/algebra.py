"""Products, linear algebra, Fourier transforms and polynomials."""

INF = "from numpy import inf\n"

CASES = [
    # A first operand that is a single number is exchanged with the second one, which decides
    # the class of the result.
    "np.inner(2j, np.array([]).view(type('Sub', (np.ndarray,), {})))",
    "np.inner(np.array(5, dtype='c16').view(type('Sub', (np.ndarray,), {})), [])",
    "np.dot(np.array([[2]]).view(type('Sub', (np.ndarray,), {})), 3)",
    "np.vdot(np.asmatrix([2, 1, 4]), [2, 6, 5])",
    "np.vdot(np.asmatrix(np.arange(0)), np.arange)",
    # The products of objects go on after an exception, and the last one is raised.
    "np.dot([None], [[3, 2.5]])",
    "np.inner([3, 2.5, 1j, 3, 0], [[1j, 1j, 0, None, None], [2, None, 2.5, None, None]])",
    "np.tensordot(np.array([0, 1j], dtype='O'), np.array, axes=([], []))",
    "np.matmul([[[None, 1], [1, 2]], [['a', 1], [1, 2]]], np.array([[1, 2], [3, 4]], dtype='O'))",
    # But not in a convolution.
    "np.polynomial.polynomial.polypow([1, None], 2)",
    # A column divided by an infinite pivot is zero.
    INF + "np.linalg.det([[2, inf, 0], [2, 2, 0], [1, -2, -3]])",
    INF + "np.linalg.inv([[inf, 8, 0], [inf, 0, 9], [9, 4, 3]])",
    INF + "np.linalg.solve([[inf, 0], [inf, 3]], [1, 2])",
    INF + "np.linalg.cholesky([[inf, inf], [inf, 8]])",
    # Extra elements of BLAS's vectors must not raise flags.
    INF + "np.vecmat([1, inf], [[1, 2, 3], [1j, 1, 1]])",
    # Complex scalars have no remainder, whatever the other operand is.
    "np.complex64(1j) % np.poly1d([8])",
    "[1, 2] // np.complex128(1)",
    "divmod(np.complex128(1), object())",
]
