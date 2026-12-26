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
    # OpenBLAS does not divide by tiny pivots, and leaves the rows where they are.
    "np.linalg.det([[1e-310, 2], [4e-310, 3]]) * 2.0 ** 1000",
    "np.linalg.inv(np.array([[1, 2j], [4, 3]]) * 1e-310)",
    # The products of the smallest matrices are fused, too: only one of the terms overflows.
    "np.array([[1e200, 1e200], [1, 1]]) @ [[1e200, 0], [-1e200, 1]]",
    # Products with vectors have the last bits of OpenBLAS's kernels for processors with AVX2.
    *[
        f"a = (np.arange(1, 1227) * 0.6180339887 % 1 - 0.4).astype({part!r}).view({dtype!r})[:611].reshape(13, 47)\n"
        "[a @ a[3], a[:, 2] @ a, a.T @ a[:, 5], np.dot(a[::2, ::3], a[0, :16]), np.dot(a[0], a[1]), np.dot(a[:, 0], a[:, 1])]"
        for part, dtype in [("f4", "f4"), ("f8", "f8"), ("f4", "c8"), ("f8", "c16")]
    ],
    # LAPACK's order of operations decides about the signs of zeros of complex numbers.
    "np.linalg.det([[0, 1], [5 + 0j, 0]])",
    "np.linalg.cholesky([[4, 1j], [-1j, 5]], upper=True)",
    "np.linalg.qr([[1, 2j], [3, 0]])",
    "np.linalg.qr([[0, 1j], [2, 0]], 'raw')",
    "np.linalg.eigh([[23, -1j], [1j, 23]])",
    "np.linalg.eigvals([[0, 1 + 0j], [0, 0]])",
    "np.linalg.svd([[2j]])",
    "np.linalg.svd([[0, 1j], [2, 0]])",
    "np.linalg.svd([[3, 0, 4j]])",
    # The determinant of a singular matrix is not zero, but whatever rounding leaves.
    "np.linalg.slogdet([[-2 - 4j, 1j * 2.0 ** -1074], [-1 + 3j, 6 * 2.0 ** -1074]])",
    # Extra elements of BLAS's vectors must not raise flags.
    INF + "np.vecmat([1, inf], [[1, 2, 3], [1j, 1, 1]])",
    # Complex scalars have no remainder, whatever the other operand is.
    "np.complex64(1j) % np.poly1d([8])",
    "[1, 2] // np.complex128(1)",
    "divmod(np.complex128(1), object())",
]
