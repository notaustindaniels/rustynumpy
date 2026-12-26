"""The functions of np.linalg, except for products, which are in products.py.

Results depend on how BLAS and LAPACK round, so matrices have small whole numbers and are
well-conditioned where that matters, and the results are compared with a tolerance. If they
are not determined, like the eigenvectors of multiple eigenvalues, or the signs of singular
vectors, the code calculates something that is, and overwrites them, so that only their shape
and layout are compared.
"""

import numpy

import values as v

REAL = v.BOOL + v.INTEGERS + ["f4", "f4", "f8", "f8", "f8", "f8"]
DTYPES = REAL + ["c8", "c16", "c16", "c16"]
# There are no functions for these.
WRONG = ["f2", "O", "S3", "M8[D]", "m8[s]", "i4,f8"]
UPLO = ["", "", "", ", 'U'", ", UPLO='U'", ", UPLO='l'", ", UPLO='X'"]


# Conditions that matrices may have to fulfil -----------------------------------


def regular(a):
    return (numpy.linalg.cond(a) < 300).all()


def has_independent_columns(a):
    """Whether the columns that determine the decomposition QR are independent."""
    return (numpy.linalg.cond(a[..., : min(a.shape[-2:])]) < 300).all()


def separated(numbers):
    """Whether numbers in the last axis are different enough for their vectors to be unique."""
    distances = abs(numbers[..., :, None] - numbers[..., None, :])
    distances[..., range(numbers.shape[-1]), range(numbers.shape[-1])] = numpy.inf
    return distances.min(initial=numpy.inf) > 0.1


def has_simple_eigenvalues(a):
    values, vectors = numpy.linalg.eig(a)
    return separated(values) and (numpy.linalg.cond(vectors) < 100).all()


def has_simple_symmetric_eigenvalues(a):
    return all(separated(numpy.linalg.eigvalsh(a, uplo)) for uplo in "LU")


def has_simple_symmetric_singular_values(a):
    values = abs(numpy.linalg.eigvalsh(a, "L"))
    return separated(values) and values.min(initial=1) > 0.1


def has_simple_singular_values(a):
    values = numpy.linalg.svdvals(a)
    return separated(values) and values.min(initial=1) > 0.1


# Matrices ----------------------------------------------------------------------


def dtype(rng, choices=DTYPES):
    chosen = rng.choice(choices)
    return ">" + chosen if rng.random() < 0.05 and chosen != "?" else chosen


def order(rng):
    return rng.choice([1, 2, 2, 2, 3, 3, 3, 4, 5, 6, rng.choice([0, 7, 9])])


def stack(rng):
    """The axes in front of those of the matrices."""
    return v.shape(rng, rng.choice([0, 0, 0, 0, 1, 1, 2]), 3)


class NotFound(Exception):
    """There are not enough matrices with some property."""


def numbers(rng, dtype, shape):
    """Random whole numbers that fit into a dtype, as an array for the generator."""
    kind = dtype.lstrip("<>")[0]
    low, high = {"?": (0, 1), "u": (0, 9)}.get(kind, (-9, 9))
    random = numpy.random.default_rng(rng.getrandbits(32))
    result = random.integers(low, high, shape, endpoint=True)
    if kind == "c":
        result = result + 1j * random.integers(low, high, shape, endpoint=True)
    return result


def matrix(rng, dtype, shape, fits=regular):
    """Random whole numbers. A condition is true for each matrix of the stack."""
    result = numbers(rng, dtype, shape)
    if 0 not in shape:
        for i in numpy.ndindex(shape[:-2]):
            for _ in range(100):
                if fits(result[i]):
                    break
                result[i] = numbers(rng, dtype, shape[-2:])
            else:
                raise NotFound
    return printed(rng, result, dtype)


def printed(rng, array, dtype):
    """The source of an array that the generator has made."""
    text = f"np.array({array.tolist()}, dtype={dtype!r})"
    if array.size == 0:
        text = f"np.zeros({array.shape}, dtype={dtype!r})"
    return v.laid_out(rng, text, array.shape, 0.4, exact=True)


def definite(rng, dtype, n, stack):
    """A Hermitian matrix with a dominant diagonal, or only one half of it."""
    a = numbers(rng, dtype, (*stack, n, n))
    is_bool = dtype == "?"
    a = numpy.tril(numpy.trunc(a.real / 4) + 1j * numpy.trunc(a.imag / 4), -1) * (not is_bool)
    a = a + a.conj().mT + numpy.eye(n) * (1 if is_bool else 3 * n + rng.randint(1, 9))
    a = a if "c" in dtype else a.real.astype(int)
    if rng.random() < 0.3:
        a = rng.choice([numpy.tril, numpy.triu])(a)
    return printed(rng, a, dtype)


def singular(rng, dtype, n, stack):
    """A matrix for which LAPACK finds a pivot that is exactly zero."""
    a = numbers(rng, dtype, (*stack, n, n))
    chosen = rng.random()
    if chosen < 0.4 or n < 2:
        a[..., rng.randrange(n), :] = 0
    elif chosen < 0.8:
        a[..., rng.randrange(n)] = 0
    else:
        a[...] = rng.choice([0, 1])
    return printed(rng, a, dtype)


def wrong_matrix(rng, fits=has_simple_singular_values):
    """Something that is not a square matrix of numbers, or not even a matrix."""
    n = order(rng)
    shape = rng.choice([(n, n + 1), (2, n + 2, n), (n,), (), (0, 3), (n, n)])
    kind = rng.choice(WRONG if shape == (n, n) or rng.random() < 0.3 else DTYPES)
    if len(shape) < 2 or kind == "i4,f8":
        return v.array(rng, kind, shape)
    if kind in DTYPES:
        return matrix(rng, kind, shape, fits)
    # Some functions accept strings and times.
    return matrix(rng, "i8", shape, fits) + f".astype({kind!r})"


def tolerance(*texts):
    """The comment that allows errors of a suitable size."""
    single = any(code in text for text in texts for code in ("f4", "c8"))
    return "  # close: 1e-5" if single else "  # close: 1e-9"


IS_UNITARY = "is_unitary = lambda a: np.allclose(a.conj().mT @ a, np.eye(a.shape[-1]), atol=1e-5)"


def maybe_other_class(rng, text, ndim=2):
    return v.subclass(rng, text, ndim) if rng.random() < 0.04 else text


# Functions ---------------------------------------------------------------------


def solve(rng):
    n = order(rng)
    outer = stack(rng)
    a_type, b_type = dtype(rng), dtype(rng)
    a_shape = v.broadcastable(rng, outer) + (n, n)
    columns = rng.choice([1, 1, 2, 3, 5, 0])
    b_shape = v.broadcastable(rng, outer) + (n, columns)
    if rng.random() < 0.35:
        b_shape = (n,)
    if rng.random() < 0.06:
        b_shape = rng.choice([(n + 1,), (n + 1, 2), (), (2, n)])
    chosen = rng.random()
    if chosen < 0.85:
        a = matrix(rng, a_type, a_shape)
    elif chosen < 0.95 and n:
        a = singular(rng, a_type, n, a_shape[:-2])
    else:
        a = wrong_matrix(rng)
    b = v.whole(rng, b_type if rng.random() < 0.95 else rng.choice(WRONG), b_shape)
    a, b = maybe_other_class(rng, a, len(a_shape)), maybe_other_class(rng, b, len(b_shape))
    return f"np.linalg.solve({a}, {b})" + tolerance(a, b)


def functions_of_square_matrices(rng):
    """inv, det, slogdet, cond and eigenvalues."""
    n = order(rng)
    shape = stack(rng) + (n, n)
    kind = dtype(rng)
    name = rng.choice(["inv", "inv", "det", "slogdet", "eigvals", "eigvalsh", "cond", "svdvals"])
    options = ""
    fits = has_simple_eigenvalues if name == "eigvals" else regular
    a = matrix(rng, kind, shape, fits)
    if rng.random() < 0.12:
        a = wrong_matrix(rng)
    elif rng.random() < 0.1 and n and name in ("inv", "det", "slogdet"):
        a = singular(rng, kind, n, shape[:-2])
    if name == "eigvalsh":
        options = rng.choice(UPLO)
    elif name == "cond":
        options = rng.choice(["", "", ", 2", ", p=-2", ", 1", ", -1", ", np.inf", ", -np.inf", ", 'fro'", ", 'nuc'", ", 3", ", 'x'"])
    a = maybe_other_class(rng, a, len(shape))
    call = f"np.linalg.{name}({a}{options})"
    return (f"w = {call}\n{SORTED}\ndel order" if name == "eigvals" else call) + tolerance(a)


def special_numbers(rng):
    """A few infinities and NaN in regular matrices: which elements of the results become NaN."""
    n = rng.choice([1, 2, 3, 4])
    kind = rng.choice(["f4", "f8", "c8", "c16"])
    name = rng.choice(["det", "inv", "solve", "cholesky", "norm", "matrix_rank", "eigvals", "eigvalsh", "svdvals", "cond", "pinv", "qr"])
    special = ["np.nan", "np.inf", "-np.inf"]
    if name in ("det", "inv", "solve"):
        # Where OpenBLAS finds the largest number of a column with NaN depends on the address.
        special = special[1:]
    elif name in ("svdvals", "pinv", "matrix_rank", "cond", "qr") or name == "cholesky" and kind[0] == "c":
        # LAPACK may calculate forever with infinities, or the result depends on the processor,
        # or on the order in which a reflection is applied.
        special = special[:1]
    shape = stack(rng) + (n, n)
    lines = [f"a = {matrix(rng, kind, shape)}.copy()"]
    if 0 not in shape:
        for _ in range(rng.choice([1, 1, 2, 3])):
            number = rng.choice(special)
            if kind[0] == "c" and rng.random() < 0.6:
                number = f"complex{rng.choice([(number, '3'), ('-1', number)])}".replace("'", "")
            lines.append(f"a[{', '.join(str(rng.randrange(length)) for length in shape)}] = {number}")
    options = {"solve": f", {v.whole(rng, kind, (n, 2))}", "qr": rng.choice(["", ", 'r'", ", 'complete'"])}.get(name, "")
    # Which elements are NaN is always the same, but not the numbers next to them.
    return "\n".join([*lines, f"np.isnan(np.linalg.{name}(a{options}))"])


def scaled(rng):
    """Matrices of numbers near the limits of the dtype. LAPACK scales them for some functions.
    For the others, results overflow, or pivots are too small to divide by them."""
    n = rng.choice([1, 2, 3, 4])
    shape = stack(rng) + (n, n)
    kind = rng.choice(["f4", "f8", "f8", "c8", "c16", "c16"])
    is_single = kind in ("f4", "c8")
    a = matrix(rng, kind, shape, lambda a: regular(a) and has_simple_eigenvalues(a))
    if rng.random() < 0.6:
        name = rng.choice(["det", "slogdet", "inv", "solve"])
        exponents = [-120, 100, 120] if is_single else [-1000, 1000, 1015]
        if name in ("det", "slogdet"):
            # The other results would overflow, some elements to NaN: this depends on the order
            # of operations.
            exponents += [-149, -148, -130, -126] if is_single else [-1074, -1073, -1030, -1022, -1020]
        exponent = rng.choice(exponents)
        if exponent < (-140 if is_single else -1060) or (name == "det" and exponent > 0):
            # The smallest numbers have only a few bits, and when a complex determinant overflows,
            # an error of the last bit becomes infinite. So let there be nothing to round.
            a = f"np.triu({a})"
        options = f", {v.whole(rng, kind, (n, 2))}" if name == "solve" else ""
        # One column may have ordinary numbers.
        scale = rng.choice([f"2.0 ** {exponent}", f"np.where(np.arange({n}) == {rng.randrange(n)}, 1.0, 2.0 ** {exponent})"])
        return f"a = np.multiply({a}, {scale}, dtype={kind!r})\nnp.linalg.{name}(a{options})" + tolerance(a)
    name = rng.choice(["eigvals", "eigvalsh", "svdvals", "norm", "qr", "pinv", "cond", "matrix_rank"])
    scale = f"2.0 ** {rng.choice([-120, -100, 100, 120] if is_single else [-1000, -600, 600, 1000, 1015])}"
    lines = [f"a = np.multiply({a}, {scale}, dtype={kind!r})", f"w = np.linalg.{name}(a{', mode=' + repr('r') if name == 'qr' else ''})"]
    if name == "eigvals":
        lines += [SORTED, "del order"]
    if name not in ("cond", "matrix_rank"):
        lines.append(f"w = w {'*' if name == 'pinv' else '/'} {scale}")
    return "\n".join(lines) + tolerance(a)


# The order of the eigenvalues of nonsymmetric matrices depends on rounding if some of them
# are found at the same time.
SORTED = "order = np.lexsort((w.imag, w.real.round(6)))\nw = np.take_along_axis(w, order, -1)"


def without_signs(call, is_sorted):
    """Eigenvalues and eigenvectors, but not the signs of the vectors. These depend on the
    number of iterations, which rounding can change."""
    lines = [
        f"w, v = {call}",
        "a = np.asarray(v)",
        "products = a[..., :, None, :] * a[..., None, :, :].conj()",
        "a[...] = 0",
    ]
    if not is_sorted:
        lines += [SORTED, "products = np.take_along_axis(products, order[..., None, None, :], -1)", "del order"]
    return "\n".join(lines)


def eig(rng):
    n = order(rng)
    a = matrix(rng, dtype(rng), stack(rng) + (n, n), has_simple_eigenvalues)
    if rng.random() < 0.08:
        a = wrong_matrix(rng)
    return without_signs(f"np.linalg.eig({maybe_other_class(rng, a)})", False) + tolerance(a)


def eigh(rng):
    n = order(rng)
    if rng.random() < 0.75:
        a = matrix(rng, dtype(rng), stack(rng) + (n, n), has_simple_symmetric_eigenvalues)
        if rng.random() < 0.08:
            a = wrong_matrix(rng)
        a = maybe_other_class(rng, a)
        return without_signs(f"np.linalg.eigh({a}{rng.choice(UPLO)})", True) + tolerance(a)
    # Eigenvalues that occur several times.
    a = printed(rng, numbers(rng, dtype(rng), stack(rng) + (n, n)), dtype(rng, ["f8", "f4", "c16", "c8"]))
    kept = rng.randint(0, max(n, 1))
    return "\n".join([
        IS_UNITARY,
        f"a = {a} * (np.add.outer(np.arange({n}), np.arange({n})) < {kept})",
        "a = np.tril(a, -1) + np.tril(a, -1).conj().mT + 3 * np.eye(a.shape[-1])",
        "w, v = np.linalg.eigh(a)",
        "good = np.allclose(v * w[..., None, :] @ v.conj().mT, a, atol=1e-5), is_unitary(v)",
        "v[...] = 0",
    ]) + tolerance(a)  # fmt: skip


def svd(rng):
    m, n = order(rng), order(rng)
    shape = stack(rng) + (m, n)
    options = v.keywords(
        rng,
        full_matrices=(0.5, rng.choice(["False", "False", "True"])),
        compute_uv=(0.2, "False"),
    )
    chosen = rng.random()
    if chosen < 0.1:
        m = n
        a = matrix(rng, dtype(rng), stack(rng) + (n, n), has_simple_symmetric_singular_values)
        a = f"np.tril({a})"
        options += ", hermitian=True"
    elif chosen < 0.2:
        a = wrong_matrix(rng)
        return f"np.linalg.svd({a}, compute_uv=False)" + tolerance(a)
    elif chosen < 0.7:
        a = matrix(rng, dtype(rng), shape, has_simple_singular_values)
    else:
        a = matrix(rng, dtype(rng), shape, lambda a: True)
        if rng.random() < 0.6:
            # A smaller rank.
            a = f"({a} * (np.arange({n}) < {rng.randint(0, n)}))"
    a = maybe_other_class(rng, a, len(shape))
    if "compute_uv" in options:
        return f"np.linalg.svd({a}{options})" + tolerance(a)
    k = min(m, n)
    lines = [
        IS_UNITARY,
        f"a = {a}",
        f"u, s, vh = np.linalg.svd(a{options})",
        "a, b = np.asarray(u), np.asarray(vh).mT",
        "good = is_unitary(a), is_unitary(b)",
    ]
    if chosen < 0.7:
        # These do not depend on the signs of the vectors.
        lines.append(f"products = a[..., :, None, :{k}] * b[..., None, :, :{k}]")
    else:
        lines.append(f"product = a[..., :{k}] * s[..., None, :] @ b[..., :{k}].mT")
    return "\n".join([*lines, "a[...] = 0", "b[...] = 0"]) + tolerance(a)


def qr(rng):
    m, n = order(rng), order(rng)
    a = matrix(rng, dtype(rng), stack(rng) + (m, n), has_independent_columns)
    if rng.random() < 0.08:
        a = wrong_matrix(rng, has_independent_columns)
    mode = rng.choice(["", "", "'complete'", "'reduced'", "'r'", "'raw'", "'full'", "'f'", "'economic'", "'e'", "'x'", "None"])
    mode = mode and f", {rng.choice(['', 'mode='])}{mode}"
    return f"np.linalg.qr({maybe_other_class(rng, a)}{mode})" + tolerance(a)


def cholesky(rng):
    n = order(rng)
    kind = dtype(rng)
    chosen = rng.random()
    if chosen < 0.7:
        a = definite(rng, kind, n, stack(rng))
    elif chosen < 0.9:
        # Indefinite matrices, which are an error, or the rest of a triangle.
        a = matrix(rng, kind, stack(rng) + (n, n), lambda a: abs(numpy.linalg.eigvalsh(a)).min(initial=1) > 0.1)
    else:
        a = wrong_matrix(rng)
    options = rng.choice(["", "", "", ", upper=True", ", upper=False", ", upper=None", ", True"])
    return f"np.linalg.cholesky({maybe_other_class(rng, a)}{options})" + tolerance(a)


def lstsq(rng):
    m, n = order(rng), order(rng)
    a_type, b_type = dtype(rng), dtype(rng)
    b_shape = rng.choice([(m,), (m, 1), (m, 2), (m, 3), (m, 0)])
    if rng.random() < 0.05:
        b_shape = rng.choice([(m + 1,), (), (2, m, 1)])
    a = matrix(rng, a_type, (m, n) if rng.random() < 0.97 else (2, m, n))
    options = rng.choice(["", "", ", None", ", rcond=1e-8", ", rcond=-1", ", 0.5"])
    if rng.random() < 0.25 and min(m, n) > 1:
        a = f"({a} * (np.arange({n}) < {rng.randint(0, n - 1)}))"
        options = ", rcond=1e-8"
    if rng.random() < 0.06:
        a = wrong_matrix(rng)
    b = v.whole(rng, b_type, b_shape)
    return f"np.linalg.lstsq({maybe_other_class(rng, a)}, {b}{options})" + tolerance(a, b)


def threshold(rng, shape):
    """A tolerance for singular values, maybe one for each matrix of a stack."""
    if len(shape) > 2 and rng.random() < 0.3:
        return v.array(rng, "f8", v.broadcastable(rng, shape[:-2]), 0).replace("np.inf", "3.0").replace("np.nan", "0.5")
    return rng.choice(["None", "0", "1e-8", "0.3", "5", "np.float32(0.25)"])


def pinv_and_rank(rng):
    m, n = order(rng), order(rng)
    name = rng.choice(["pinv", "matrix_rank"])
    symmetric = rng.random() < 0.2
    shape = stack(rng) + (n if symmetric else m, n)
    fits = has_simple_symmetric_singular_values if symmetric else has_simple_singular_values
    a = matrix(rng, dtype(rng), shape, fits)
    names = ["rcond", "rtol"] if name == "pinv" else ["tol", "rtol"]
    options = v.keywords(rng, **{names[0]: (0.25, threshold(rng, shape)), names[1]: (0.2, threshold(rng, shape))})
    if symmetric:
        a = f"np.tril({a})"
        options += ", hermitian=True"
    chosen = rng.random()
    if chosen < 0.08:
        a = wrong_matrix(rng)
    elif chosen < 0.3:
        a = f"({a} * (np.arange({n}) < {rng.randint(0, n)}))"
        options = f", {names[1]}=1e-8"
    return f"np.linalg.{name}({maybe_other_class(rng, a, len(shape))}{options})" + tolerance(a)


def norm(rng):
    """norm, vector_norm and matrix_norm."""
    shape = v.shape(rng, rng.choice([0, 1, 1, 2, 2, 2, 3, 4]))
    ndim = len(shape)
    kind = rng.choice(v.NUMBERS * 3 + ["O"] * 3 + ["S3", "m8[s]", "M8[D]"])
    if kind in ("f4", "f8", "c8", "c16") and rng.random() < 0.5:
        a = v.fractions(rng, kind, shape)
    else:
        a = v.whole(rng, kind, shape, special=rng.choice([[], [], ["np.nan", "np.inf", "-np.inf", "-0.0"]]))
    a = maybe_other_class(rng, a, ndim)
    keepdims = v.keywords(rng, keepdims=(0.3, "True"))
    ords = ["None", "2", "1", "-1", "np.inf", "-np.inf", "0", "-2", "3", "0.5", "2.5", "-3", "'fro'", "'nuc'", "'f'", "'x'", "1j", "'inf'"]
    ord = rng.choice(ords[:7]) if rng.random() < 0.6 else rng.choice(ords)
    name = rng.choice(["norm", "norm", "norm", "vector_norm", "matrix_norm"])
    options = v.keywords(rng, ord=(0.7, ord)) + keepdims
    if name != "matrix_norm":
        axis = v.axis(rng, ndim, none=0.3, several=0)
        if ndim >= 2 and rng.random() < (0.5 if name == "norm" else 0.3):
            count = 2 if name == "norm" else rng.randint(1, ndim)
            axis = tuple(a - ndim if rng.random() < 0.3 else a for a in rng.sample(range(ndim), count))
        if rng.random() < 0.03:
            axis = rng.choice(["(0, 0)", "1.5", "'a'", "[0, 1]", "()", "(0, 1, 2)"])
        options += v.keywords(rng, axis=(0.6, axis))
    text = f"np.linalg.{name}({a}{options})"
    # Singular values are not exact.
    return text + tolerance(a) if "ord=" in options and ord in ("2", "-2", "'nuc'") else text


def tensors(rng):
    """tensorinv and tensorsolve."""
    shapes = {1: [(1,), (1, 1), ()], 2: [(2,), (1, 2)], 4: [(2, 2), (4,)], 6: [(2, 3), (6,), (3, 2)]}
    n = rng.choice(list(shapes))
    a = matrix(rng, dtype(rng), (n, n))
    first, second = rng.choice(shapes[n]), rng.choice(shapes[n])
    a = f"{a}.reshape({first + second})"
    if rng.random() < 0.5:
        options = f", {rng.choice(['', 'ind='])}{len(first)}" if len(first) != 2 or rng.random() < 0.5 else ""
        if rng.random() < 0.1:
            options = rng.choice([", 0", ", -1", ", 3", ", 1.0"])
        return f"np.linalg.tensorinv({a}{options})" + tolerance(a)
    b = v.whole(rng, dtype(rng), first)
    options = ""
    if rng.random() < 0.3:
        ndim = len(first + second)
        axes = rng.sample(range(ndim), rng.randint(0, ndim))
        places = [i for i in range(ndim) if i not in axes] + axes
        inverse = [places.index(i) for i in range(ndim)]
        a = f"{a}.transpose({inverse})"
        options = f", axes={rng.choice([axes, tuple(axes), axes[::-1]])}"
    return f"np.linalg.tensorsolve({a}, {b}{options})" + tolerance(a, b)


def large_matrices(rng):
    """Matrices that are larger than the blocks of LAPACK's algorithms."""
    m, n = (rng.choice([12, 20, 26, 33, 40, 65, 70]) for _ in range(2))
    n = rng.choice([m, m, n])
    kind = rng.choice(["f8", "f8", "c16", "f4", "c8"])
    a = f"a = np.random.default_rng({rng.randrange(1000)}).integers(-9, 10, ({m}, {n})).astype({kind!r})"
    if kind[0] == "c":
        a += f" * (1 + 1j * (np.arange({n}) % 3))"
    chosen = rng.random()
    if chosen < 0.1:
        return f"{a}\nu, s, vh = np.linalg.svd(a, full_matrices=False)\nu = u * s @ vh\nvh[...] = 0  # close: 1e-4"
    if m == n and chosen < 0.25:
        return f"{a}\nw, v = np.linalg.eig(a)\nv = a @ v - v * w\n{SORTED}\ndel order  # close: 1e-3"
    calls = ["qr(a)", "qr(a, 'complete')", "qr(a, 'raw')", "svdvals(a)", "pinv(a)", "matrix_rank(a)", "norm(a, 2)", "norm(a, 'nuc')",
             f"lstsq(a, a[:, :2] + np.arange({m})[:, None], rcond=1e-10)"]  # fmt: skip
    if m == n:
        calls += ["solve(a, a[:, ::3] + 1)", "inv(a)", "slogdet(a)", "cond(a)", "cond(a, 1)",
                  "eigvalsh(a)", "eigvalsh(a, 'U')", "cholesky(a @ a.conj().T + np.eye(len(a)))"]  # fmt: skip
    # Large matrices have larger condition numbers.
    return f"{a}\nnp.linalg.{rng.choice(calls)}  # close: {'1e-3' if kind in ('f4', 'c8') else '1e-7'}"


CASES = [
    (solve, 10),
    (functions_of_square_matrices, 20),
    (special_numbers, 2),
    (scaled, 3),
    (eig, 7),
    (eigh, 9),
    (svd, 12),
    (qr, 10),
    (cholesky, 7),
    (lstsq, 8),
    (pinv_and_rank, 8),
    (norm, 20),
    (tensors, 5),
    (large_matrices, 4),
]


def case(rng):
    functions, weights = zip(*CASES)
    while True:
        try:
            return rng.choices(functions, weights)[0](rng)
        except NotFound:
            pass
