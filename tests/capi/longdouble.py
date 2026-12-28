"""Exercise the native long double from scalar creation through array kernels."""

import ctypes

import numpy as np


def check():
    real = np.longdouble
    pair = np.clongdouble
    info = np.finfo(real)
    size = ctypes.sizeof(ctypes.c_longdouble)
    assert np.dtype(real).itemsize == size
    assert np.dtype(pair).itemsize == 2 * size
    assert np.dtype(real).alignment == ctypes.alignment(ctypes.c_longdouble)
    assert info.bits == size * 8
    assert np.finfo(pair).nmant == info.nmant
    assert np.finfo(real).max == real(str(info.max))
    assert np.isfinite(info.max)
    assert info.smallest_subnormal == np.nextafter(real(0), real(1))
    assert np.ldexp(real(1), info.minexp) == info.smallest_normal
    one = real(1)
    up = np.nextafter(one, real(2))
    assert up - one == info.eps and one + info.eps == up
    assert not up.is_integer()
    assert up.as_integer_ratio() == (2**info.nmant + 1, 2**info.nmant)
    assert int(np.ldexp(up, info.nmant)) == 2**info.nmant + 1
    for text, error, message in (
        ("nan", ValueError, "cannot convert longdouble NaN to integer"),
        ("inf", OverflowError, "cannot convert longdouble infinity to integer"),
        ("-inf", OverflowError, "cannot convert longdouble infinity to integer"),
    ):
        for convert in (int, lambda x: np.strings.mod("%d", x)):
            try:
                convert(real(text))
            except error as exc:
                assert str(exc) == message
            else:
                raise AssertionError(f"accepted non-finite long double {text}")
    assert real(str(up)) == up
    truth = np.array([2.5, -np.inf, np.nan, -0.0, 0, -np.nan, 1e300], dtype=real)
    if info.nmant == 63 and size == 16 and np.little_endian:
        # x87 storage has six padding bytes, even on a negative zero.
        truth.view("u1").reshape(-1, size)[:, 10:] = 0xA5
    for values in (truth, truth.astype(truth.dtype.newbyteorder())):
        assert np.count_nonzero(values) == 5
        assert values.nonzero()[0].tolist() == [0, 1, 2, 5, 6]
        assert np.where(values[::-1])[0].tolist() == [0, 1, 4, 5, 6]
    assert real(np.format_float_positional(up)) == up
    assert real(np.format_float_scientific(up)) == up
    x = np.array([one, up], dtype=real)
    z = np.array(x, dtype=pair)
    z.imag = -x
    assert z.real.dtype == z.imag.dtype == x.dtype
    assert z[1].real == up and z[1].imag == -up
    assert z.item(1) == z[1]
    assert np.imag(z)[1] == -up and np.real(z)[1] == up
    assert x.astype("U").astype("g")[1] == up
    assert x.astype("T").astype("g")[1] == up
    assert np.fromstring(f"1 {up!s}", dtype="g", sep=" ")[1] == up
    for arr in [x, z]:
        assert arr[0] != arr[1]
        assert np.array_equal(np.sort(arr[::-1]), arr)
        assert np.array_equal(np.partition(arr[::-1], 0), arr)
        assert np.argsort(arr[::-1]).tolist() == [1, 0]
        assert np.argmax(arr) == 1 and np.argmin(arr[::-1]) == 1
        assert np.count_nonzero(arr) == 2
        assert np.array_equal(
            arr.astype(arr.dtype.newbyteorder()).astype(arr.dtype), arr
        )
        unaligned = np.ndarray(
            arr.shape, arr.dtype, buffer=bytearray(arr.nbytes + 1), offset=1
        )
        unaligned[:] = arr
        assert np.array_equal(unaligned + arr, arr * 2)
        assert np.array_equal(unaligned.byteswap().byteswap(), arr)
        m = np.eye(2, dtype=arr.dtype)
        assert np.array_equal(np.matmul(m, arr), arr)
        assert np.array_equal(np.vecmat(arr, m), arr.conj())
        assert np.array_equal(np.matvec(m, arr), arr)
        assert np.array_equal(np.einsum("ij,j->i", m, arr), arr)
        assert np.vdot(arr, arr) == np.vecdot(arr, arr)
        assert np.dot(arr, m[1]) == arr[1]
    assert np.fft.fft(z)[1] == z[0] - z[1]
    assert np.fft.rfft(x)[1] == -info.eps
    for n in (3, 5, 7, 11, 16, 19, 257):
        # Keep both components and a negative-stride input. Include the
        # special radix passes, generic-prime pass and Bluestein's algorithm.
        signal = ((np.arange(3 * n, dtype=real) % 13) / real(13)).reshape(3, n)[:, ::-1]
        spectrum = np.fft.rfft(signal)
        assert spectrum.dtype == pair
        restored = np.fft.irfft(spectrum, n)
        assert restored.dtype == real
        assert np.max(np.abs(restored - signal)) < 64 * info.eps
        complex_signal = signal.astype(pair)
        complex_signal.imag = signal[::-1]
        transformed = np.fft.fft(complex_signal)
        assert transformed.dtype == pair
        assert np.max(np.abs(np.fft.ifft(transformed) - complex_signal)) < 64 * info.eps
    if size > 8:
        assert info.nmant in (63, 112)
        assert info.minexp == -16382 and info.maxexp == 16384
        assert float(up) == 1.0 and up != 1.0
        assert np.dtype("f16") == np.dtype("float128") == x.dtype
        assert np.dtype("c32") == np.dtype("complex256") == z.dtype
        high = real("1e4000")
        low = real("1e-4000")
        assert high > real("1e308") and low > 0 and np.isfinite(high)
        assert np.min_scalar_type(high) == np.dtype("g")
        assert np.sqrt(np.ldexp(one, 14000)) == np.ldexp(one, 7000)
        assert np.isfinite(np.log(high))
        assert int(real(2**64 - 1)) == 2**64 - 1
        assert int((pair(0) + (2**54 + 1)).real) == 2**54 + 1
        assert int((np.zeros(1, dtype=real) + (2**54 + 1))[0]) == 2**54 + 1
        assert np.conjugate(z[1]) == z.conj()[1]
        assert np.array([2**64 - 1], "Q").astype("g").astype("Q")[0] == 2**64 - 1
    return x, z


if __name__ == "__main__":
    check()
    print("long double array and scalar checks passed", np.finfo(np.longdouble).nmant)
