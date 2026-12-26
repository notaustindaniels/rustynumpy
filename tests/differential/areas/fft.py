"""The Fourier transforms of np.fft and the functions that belong to them.

The results are the same to the last bit, so all numbers are allowed.
"""

import values as v

ONE_AXIS = ["fft", "ifft", "rfft", "irfft", "hfft", "ihfft"]
TWO_AXES = ["fft2", "ifft2", "rfft2", "irfft2"]
ANY_AXES = ["fftn", "ifftn", "rfftn", "irfftn"]
DTYPES = v.NUMBERS * 6 + ["f4", "f8", "c8", "c16"] * 8 + ["O", "S3", "m8[s]", "M8[D]", "V4"]
# Primes, powers, products of the factors that have their own code, and long ones for
# which it takes another algorithm.
LENGTHS = [
    *range(1, 13), 15, 16, 17, 19, 21, 24, 25, 27, 30, 32, 33, 35, 49, 55, 60, 64, 77, 97, 101,
    121, 128, 131, 210, 243, 256, 257, 331,
]  # fmt: skip


def number_of_points(rng, length):
    """The argument `n`: the length, something near to it, or something wrong."""
    if rng.random() < 0.04:
        return rng.choice(["0", "-1", "-3", "2.5", "3.0", "'a'", "None", "np.int8(3)", "np.array(4)", "[3]", "True"])
    return str(rng.choice([length, length + 1, max(length - 1, 1), 2 * length, rng.choice(LENGTHS[:20])]))


def norm(rng):
    if rng.random() < 0.06:
        return rng.choice(["'other'", "1", "[]", "'ORTHO'", "True"])
    return rng.choice(["None", "'backward'", "'ortho'", "'ortho'", "'forward'", "'forward'"])


def array(rng, shape):
    """The operand, whose rows may be long."""
    dtype = rng.choice(DTYPES)
    size = 1
    for length in shape:
        size *= length
    if dtype[0] in "fc" and (size > 40 or rng.random() < 0.2):
        text = f"np.random.standard_normal({shape})"
        if dtype[0] == "c":
            text += f" + 1j * np.random.standard_normal({shape})"
        return v.laid_out(rng, f"({text}).astype({dtype!r})", shape)
    if rng.random() < 0.05 and dtype[0] in "iufc":
        dtype = ">" + dtype
    text = v.array(rng, dtype, shape)
    if rng.random() < 0.05 and 0 not in shape:
        # The list of an array without elements would lose axes.
        text = f"{text}.tolist()"
    elif rng.random() < 0.05:
        text = v.subclass(rng, text, len(shape))
    return text


def shape_with_length(rng):
    """A shape where one axis has some length, and the number of that axis."""
    ndim = rng.choice([1, 1, 1, 2, 2, 3])
    shape = list(v.shape(rng, ndim, 5))
    axis = rng.randrange(ndim)
    shape[axis] = rng.choice(LENGTHS[: rng.choice([12, len(LENGTHS)])])
    if rng.random() < 0.04:
        shape[axis] = 0
    return tuple(shape), axis


def result_shape(name, shape, axis, n):
    """The shape of the result, so that most arrays for `out` are right."""
    if name in ("rfft", "ihfft"):
        n = n // 2 + 1
    return shape[:axis] + (n,) + shape[axis + 1 :]


def one_axis(rng):
    """fft, ifft, rfft, irfft, hfft, ihfft with n, axis, norm and out."""
    name = rng.choice(ONE_AXIS)
    shape, axis = shape_with_length(rng)
    if rng.random() < 0.02:
        return f"np.fft.{name}({v.array(rng, 'f8', ())})"
    length = shape[axis]
    if length == 0 and name in ("irfft", "hfft"):
        # NumPy reads elements that do not exist.
        name = "rfft"
    options, n = "", length
    if name in ("irfft", "hfft"):
        n = 2 * (length - 1)
        if n == 0 and rng.random() < 0.8:
            options, n = f", {rng.choice([1, 2])}", 1
    if not options and rng.random() < 0.4:
        points = number_of_points(rng, n)
        options += f", {rng.choice(['', 'n='])}{points}"
        n = int(points) if points.isdigit() else n
    if axis != len(shape) - 1 or rng.random() < 0.2:
        if rng.random() < 0.03:
            options += f", axis={rng.choice([len(shape), -len(shape) - 1, 'None', '1.0', '(0,)'])}"
        else:
            options += f", axis={rng.choice([axis, axis - len(shape)])}"
    options += v.keywords(rng, norm=(0.4, norm(rng)))
    text = array(rng, shape)
    if rng.random() > 0.15:
        return f"np.fft.{name}({text}{options})"
    # A suitable array for the result, or the operand itself.
    if name in ("fft", "ifft") and rng.random() < 0.3 and "tolist" not in text:
        return f"a = np.array({text})\nresult = np.fft.{name}(a{options}, out=a)\nresult is a"
    right = ["f8", "f4"] if name in ("irfft", "hfft") else ["c16", "c8"]
    dtype = rng.choice(right) if rng.random() < 0.85 else rng.choice(DTYPES)
    wanted = result_shape(name, shape, axis, n)
    if rng.random() < 0.08:
        wanted = rng.choice([wanted[1:], wanted + (1,), wanted[:-1] + (3,)])
    out = v.laid_out(rng, f"np.zeros({wanted}, {dtype!r})", wanted, 0.4)
    if rng.random() < 0.03:
        out = rng.choice(["[1, 2]", "3", f"({out},)"])
    return f"out = {out}\nresult = np.fft.{name}({text}{options}, out=out)\nresult is out"


def several_axes(rng):
    """The transforms of two or any number of axes with s, axes, norm and out."""
    name = rng.choice(TWO_AXES + ANY_AXES)
    ndim = rng.choice([1, 2, 2, 2, 3, 3, 4]) if name in ANY_AXES else rng.choice([2] * 10 + [3] * 5 + [1])
    shape = tuple(rng.choice([1, 2, 3, 4, 5, 6, 7, 8]) for _ in range(ndim))
    if rng.random() < 0.04 and name not in ("irfft2", "irfftn"):
        shape = (0,) + shape[1:]
    options, axes = "", None
    if rng.random() < 0.4:
        count = 2 if name in TWO_AXES or rng.random() < 0.3 else rng.randint(1, ndim)
        axes = rng.sample(range(ndim), min(count, ndim))
        if rng.random() < 0.06:
            axes.append(rng.choice([axes[0], 0, 5, -1]))
        axes = [axis - ndim if rng.random() < 0.3 else axis for axis in axes]
        options += f", axes={tuple(axes) if rng.random() < 0.5 else axes}"
    if rng.random() < 0.4:
        count = len(axes) if axes else 2 if name in TWO_AXES else ndim
        if rng.random() < 0.06:
            count += rng.choice([-1, 1])
        s = [rng.choice([1, 2, 3, 4, 5, 6, 8, 9, -1]) for _ in range(count)]
        if rng.random() < 0.05 and s:
            s[rng.randrange(len(s))] = rng.choice([None, 0, -2, 2.0])
        options += f", s={tuple(s) if rng.random() < 0.5 else s}"
    options += v.keywords(rng, norm=(0.3, norm(rng)))
    text = array(rng, shape)
    if rng.random() < 0.1 and "s=" not in options and (axes is None or max(axes) < ndim):
        last = (axes or [ndim - 1])[-1] % ndim
        wanted = list(shape)
        if name.startswith("rfft"):
            wanted[last] = wanted[last] // 2 + 1
        if name.startswith("irfft"):
            wanted[last] = 2 * wanted[last] - 2
        dtype = "f8" if name.startswith("irfft") else "c16"
        return f"out = np.zeros({tuple(wanted)}, {dtype!r})\nresult = np.fft.{name}({text}{options}, out=out)\nresult is out"
    return f"np.fft.{name}({text}{options})"


def frequencies(rng):
    name = rng.choice(["fftfreq", "rfftfreq"])
    n = rng.choice([*range(1, 9), 10, 17, "np.int8(5)", "5"])
    if rng.random() < 0.15:
        n = rng.choice([0, -1, -4, "2.0", "'a'", "None", "np.array(4)", "np.array([4])", "True"])
    spacing = rng.choice([1, 0.5, 2.5, 0.0, -1, "np.float32(0.1)", "1j", "'a'", "np.array([1.0, 2.0])", "np.arange(1, 6)", "None"])
    options = v.keywords(rng, d=(0.6, spacing), device=(0.05, rng.choice(["'cpu'", "'gpu'", "None"])))
    return f"np.fft.{name}({n}{options})"


def shifts(rng):
    name = rng.choice(["fftshift", "ifftshift"])
    shape = v.shape(rng)
    a = v.array(rng, rng.choice(DTYPES), shape)
    if rng.random() < 0.1:
        a = f"{a}.tolist()"
    axis = v.axis(rng, len(shape), several=0.4)
    options = v.keywords(rng, axes=(0.6, axis))
    if rng.random() < 0.04:
        options = f", axes={rng.choice(['1.0', '(0, 0)', '[0]', '()'])}"
    return f"np.fft.{name}({a}{options})"


CASES = [(one_axis, 55), (several_axes, 28), (frequencies, 7), (shifts, 10)]


def case(rng):
    functions, weights = zip(*CASES)
    return rng.choices(functions, weights)[0](rng)
