"""Golden data for the pocketfft kernels: what NumPy's FFT gufuncs write for strided operands.

Inputs come from a small random generator that the Rust test implements as well, so that
only outputs have to be stored: completely for short transforms, as a hash for long ones.
"""

import math

import golden

import numpy as np
import numpy.fft._pocketfft_umath as pfu
from numpy.lib.stride_tricks import as_strided

MASK = (1 << 64) - 1
rng = np.random.default_rng(20250)


def stream(seed, count, kind, single):
    """`count` numbers in [-1, 1), for kind "w" times a random power of two."""
    state = np.uint64(seed) + np.arange(1, count + 1, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)
    z = (state ^ (state >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    if single:
        x = np.ldexp((z >> np.uint64(40)).astype(float), -23) - 1.0
    else:
        x = np.ldexp((z >> np.uint64(11)).astype(float), -52) - 1.0
    if kind == "w":
        x = np.ldexp(x, (z & np.uint64(63)).astype(int) - 32)
    return x.astype(np.float32 if single else np.float64)


def digest(parts):
    """Hash of the bits of the numbers; all NaNs count as the positive quiet one."""
    parts = np.where(np.isnan(parts), np.array(np.nan, parts.dtype), parts)
    h = 0xCBF29CE484222325
    for word in parts.view(f"u{parts.itemsize}").tolist():
        h = (h ^ word) * 0x100000001B3 & MASK
        h ^= h >> 32  # or else differences in two sign bits would cancel
    return f"{h:016x}"


def real(single):
    return np.float32 if single else np.float64


def cplx(single):
    return np.complex64 if single else np.complex128


FFT, IFFT, RFFT, IRFFT = "fft", "ifft", "rfft", "irfft"


def points(func, n):
    """Number of (input, output) points of a transform of length n that is not padded."""
    return {FFT: (n, n), IFFT: (n, n), RFFT: (n, n // 2 + 1), IRFFT: (n // 2 + 1, n)}[func]


def layout(style, outer, count):
    """(offset, outer stride, inner stride, buffer length) in elements."""
    si, step = {
        "contiguous": (count, 1),
        "gaps": (3 * count + 1, 3),
        "transposed": (1, outer),
        "transposed gaps": (2, 2 * outer + 1),
        "reversed": (-count, -1),
        "inner reversed": (count + 2, -1),
        "broadcast": (0, 2),
    }[style]
    ends = [(outer - 1) * si, max(count - 1, 0) * step]
    low = sum(min(e, 0) for e in ends)
    high = sum(max(e, 0) for e in ends)
    return -low, si, step, high - low + 1


def view(base, lay, outer, count):
    offset, si, step, _ = lay
    size = base.itemsize
    return as_strided(base[offset:], (outer, count), (si * size, step * size))


def record(func, n, single, *, nin=None, outer=1, styles=("contiguous", "contiguous"), factor=1.0,
           kind="u", data=None, full=False, seed=None):
    default_in, nout = points(func, n)
    nin = default_in if nin is None else nin
    ilay, olay = layout(styles[0], outer, nin), layout(styles[1], outer, nout)
    rec = {"f": func, "t": "f4" if single else "f8", "n": n, "outer": outer, "nin": nin, "nout": nout,
           "in": ilay, "out": olay}
    parts = ilay[3] * (1 if func == RFFT else 2)
    if data is None:
        seed = int(rng.integers(1 << 62)) if seed is None else seed
        rec["seed"], rec["kind"] = str(seed), kind
        base = stream(seed, parts, kind, single)
    else:
        base = np.asarray(data, real(single)).copy()
        assert base.size == parts
        rec["x"] = golden.raw(base)
    if func != RFFT:
        base = base.view(cplx(single))
    # Parts that a transform does not write must keep their value.
    out = np.full(olay[3] * (1 if func == IRFFT else 2), 7, real(single))
    outview = view(out if func == IRFFT else out.view(cplx(single)), olay, outer, nout)
    factor = np.asarray(factor, real(single))
    rec["factor"] = golden.raw(factor)
    ufunc = {FFT: pfu.fft, IFFT: pfu.ifft, IRFFT: pfu.irfft,
             RFFT: pfu.rfft_n_odd if n % 2 else pfu.rfft_n_even}[func]
    x = view(base, ilay, outer, nin)
    with np.errstate(all="ignore"):
        ufunc(x, factor, axes=[(-1,), (), (-1,)], out=outview)
    if full:
        rec["y"] = golden.raw(out)
    else:
        rec["hash"] = digest(out)
    return rec, x, outview


NORMS = ("backward", "ortho", "forward")


def normed(func, n, single, norm, **kwargs):
    """Record a call of the public function with its normalisation."""
    direction = norm
    if func in (IFFT, IRFFT):
        direction = {"backward": "forward", "forward": "backward", "ortho": "ortho"}[norm]
    dtype = real(single)
    factor = {"backward": 1, "ortho": np.reciprocal(np.sqrt(n, dtype=dtype)),
              "forward": np.reciprocal(n, dtype=dtype)}[direction]
    rec, x, out = record(func, n, single, factor=factor, **kwargs)
    # With the Python integer 1 as factor NumPy selects the double precision loop and rounds the
    # result, so the public function says nothing about the single precision loop then.
    if not (single and direction == "backward"):
        expected = getattr(np.fft, func)(x, n, axis=-1, norm=norm)
        assert expected.dtype == out.dtype and expected.tobytes() == out.tobytes()
    return rec


def primes(low, high):
    return [p for p in range(max(low, 2), high) if all(p % d for d in range(2, math.isqrt(p) + 1))]


def records():
    sizes = list(range(1, 131)) + primes(131, 1010) + [2**k for k in range(8, 15)]
    # Products of small primes, prime powers, Bluestein (large primes and multiples of them).
    sizes += [135, 143, 144, 154, 165, 169, 189, 210, 221, 231, 240, 243, 286, 289, 315, 343, 360,
              385, 429, 450, 462, 480, 500, 525, 625, 630, 693, 720, 729, 770, 847, 875, 1000,
              1001, 1155, 1200, 1331, 1536, 1575, 1617, 2187, 2197, 2310, 2401, 2744, 3003, 3125,
              3600, 4097, 4913, 5000, 5005, 5120, 6561, 6859, 7000, 7680, 9240, 10000, 10007,
              12007, 14641, 15015, 2 * 1009, 3 * 499, 4 * 251, 8 * 127, 9 * 113, 16 * 61, 2 * 5003]
    turn = 0
    for n in sizes:
        for func in (FFT, IFFT, RFFT, IRFFT):
            for single in (False, True):
                yield normed(func, n, single, NORMS[turn % 3], full=n <= 40)
                turn += 1
        turn += 2
    yield normed(FFT, 100003, False, "backward")
    yield normed(RFFT, 131072, True, "ortho")
    yield normed(IRFFT, 100000, False, "backward")

    # Truncated and padded inputs, both ways, contiguous.
    for n in (1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 16, 26, 30, 101, 254, 509):
        for func in (FFT, IFFT, RFFT, IRFFT):
            count = points(func, n)[0]
            for nin in {0 if func != IRFFT else 1, 1, count // 2 + 1, count - 1, count + 1, 2 * count + 3}:
                if nin > 0 or func != IRFFT and nin == 0:
                    for single in (False, True):
                        yield normed(func, n, single, NORMS[turn % 3], nin=nin, kind="w")
                        turn += 1

    # Batches: every remainder of the vector lengths, all layouts, factors that vary.
    ins = ("contiguous", "gaps", "transposed", "transposed gaps", "reversed", "inner reversed", "broadcast")
    for turn in range(900):
        func = (FFT, IFFT, RFFT, IRFFT)[turn % 4]
        single = turn // 4 % 2 == 1
        n = int(rng.choice([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 20, 22, 24, 25, 26, 27,
                            32, 33, 34, 35, 39, 45, 49, 52, 63, 65, 77, 85, 88, 91, 101, 106, 121,
                            128, 169, 211, 227]))
        count = points(func, n)[0]
        nin = count
        if rng.random() < 0.4:
            nin = int(rng.integers(func == IRFFT, 2 * count + 2))
        outer = int(rng.integers(1, 20))
        factor = float(rng.standard_normal())
        if rng.random() < 0.15:
            factor = rng.standard_normal(outer)
        styles = str(rng.choice(ins)), str(rng.choice(ins[:-1]))
        yield record(func, n, single, nin=nin, outer=outer, styles=styles, factor=factor,
                     kind="uw"[turn // 8 % 2])[0]

    # Special values, one at a time and everywhere.
    for n in (1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 16, 22, 26, 59, 101):
        for func in (FFT, IFFT, RFFT, IRFFT):
            parts = points(func, n)[0] * (1 if func == RFFT else 2)
            for single in (False, True):
                info = np.finfo(real(single))
                special = [np.inf, -np.inf, np.nan, info.max, -info.max, info.smallest_subnormal, -0.0]
                for value in special[:3] + special[5:6] if n > 16 else special:
                    # A NaN is copied everywhere, so for long transforms zeros are more telling.
                    x = stream(turn, parts, "u", single) if n <= 16 else np.zeros(parts)
                    x[int(rng.integers(parts))] = value
                    yield record(func, n, single, data=x, full=n <= 13)[0]
                    turn += 1
                for value in (0.0, -0.0, 3 * info.smallest_subnormal, info.max):
                    yield record(func, n, single, data=np.full(parts, value), full=n <= 13, factor=-0.5)[0]
                # The imaginary parts that irfft ignores, and first values that make pocketfft's zeros
                # negative.
                yield record(func, n, single, data=-stream(turn, parts, "u", single), full=n <= 13,
                             factor=-1.0)[0]
                x = np.zeros(parts)
                x[0] = -1.0
                yield record(func, n, single, data=x, full=n <= 13)[0]

    # Batches of long transforms, which the Rust code treats differently if they are contiguous.
    for func in (FFT, IFFT, RFFT, IRFFT):
        for single in (False, True):
            for style in ("contiguous", "transposed"):
                yield record(func, 90000, single, outer=5, styles=(style, style), factor=0.75)[0]


def twiddle(n, angle, k):
    """exp(2 pi i k / n), computed like pocketfft's sincos_2pibyn."""

    def calc(x):
        x *= 8
        if x >= 4 * n:
            c, s = calc_half(8 * n - x)
            return c, -s
        return calc_half(x)

    def calc_half(x):
        if x < n:
            return math.cos(x * angle), math.sin(x * angle)
        if x < 2 * n:
            return math.sin((2 * n - x) * angle), math.cos((2 * n - x) * angle)
        x -= 2 * n
        if x < n:
            return -math.sin(x * angle), math.cos(x * angle)
        return -math.cos((2 * n - x) * angle), math.sin((2 * n - x) * angle)

    shift = 1
    while (1 << shift) ** 2 < (n + 2) // 2:
        shift += 1
    upper = 2 * k <= n
    k = k if upper else n - k
    low, high = k & ((1 << shift) - 1), k >> shift
    a = calc(low) if low else (1.0, 0.0)
    b = calc(high << shift) if high else (1.0, 0.0)
    r, i = a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]
    return r, i if upper else -i


def twiddles():
    """Entries of the twiddle table. Its angle comes from x87 long double arithmetic."""
    assert np.finfo(np.longdouble).nmant == 63, "needs the long double of x86"
    quarter_pi = np.longdouble("3.141592653589793238462643383279502884197") / 4
    ns = list(range(1, 200)) + [int(rng.integers(1 << k, 2 << k)) for k in range(8, 28) for _ in range(12)]
    for n in ns:
        angle = float(quarter_pi / np.longdouble(n))
        ks = sorted({0, 1, n // 2, n - 1} | {int(k) for k in rng.integers(n, size=8)} - {n})
        ks = [k for k in ks if k < n]
        yield {"n": n, "k": ks, "w": golden.raw([twiddle(n, angle, k) for k in ks])}


golden.write_records("fft", "pocketfft", records())
golden.write_records("fft", "pocketfft_twiddle", twiddles())
