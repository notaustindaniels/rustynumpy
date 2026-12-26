"""Results without dimensions, which are NumPy's scalars: their byte order, how they are assigned
to an output, the names of their floating point errors, and how they look in messages. Also the
largest numbers of bins and dimensions."""

import numpy as np
from stat_calls import METHODS, Recorder

call = Recorder("statistics_scalars")
nan = np.nan


def swapped(a):
    return a.astype(a.dtype.newbyteorder("S"))


def byte_orders():
    for char in "hLefd":
        a = swapped(np.array([3, 1, 2, 9], char))
        for keepdims in [False, True]:
            call("median", a, keepdims=keepdims)
            call("nanmedian", a, keepdims=keepdims)
            for method in ["lower", "nearest", "closest_observation", "linear", "midpoint"]:
                for q in [0, 1.0, 0.5, np.array([0.5])]:
                    call("quantile", a, q, method=method, keepdims=keepdims)
                    call("nanquantile", a, q, method=method, keepdims=keepdims)
                    call("nanquantile", a[None], q, axis=1, method=method, keepdims=keepdims)
        if char in "efd":
            some = swapped(np.array([nan, 1, 2, 9], char))
            for b in [some, swapped(np.full(3, nan, char))]:
                for keepdims in [False, True]:
                    for name in ["median", "nanmedian"]:
                        call(name, b, keepdims=keepdims)
                        call(name, b[None], axis=1, keepdims=keepdims)
                        # The message has the dtype.
                        call(name, b, axis=0, keepdims=keepdims, out=np.zeros([1] * keepdims, "i"))
                    for name in ["quantile", "nanquantile"]:
                        for method in ["lower", "linear", "inverted_cdf"]:
                            call(name, b, 0.5, method=method, keepdims=keepdims)
                            call(name, b[None], 0.5, axis=1, method=method, keepdims=keepdims)
                        weights = np.ones(b.size)
                        call(name, b, 0.5, method="inverted_cdf", weights=weights, keepdims=keepdims)


def names_of_errors():
    """The quantile as a scalar of an unsigned dtype, whose arithmetic wraps."""
    a = np.array([3.0, 1.0, 2.0])
    for method in METHODS:
        for q in [np.uint8(0), np.uint64(0), np.uint8(1), np.int8(0), np.array([0, 1], "B"), 0]:
            for name in ["quantile", "nanquantile"]:
                call(name, a, q, method=method)
        call("quantile raise", a, np.uint8(0), method=method)


def assigned():
    """Weighted quantiles that are written to `out` as scalars or as arrays."""
    lanes = np.array([[1.5, 300.0, 2.0], [nan, nan, nan], [nan, 1.0, 1e30]])
    kwargs = {"method": "inverted_cdf"}
    for a in [lanes, lanes[:1], lanes[1:2], lanes[2:], np.nan_to_num(lanes)]:
        for char in "bBlefdFD":
            for q in [0.5, 1, np.array([0.25, 1])]:
                for axis in [1, None]:
                    shape = np.shape(q) + ((len(a),) if axis else ())
                    for name in ["quantile", "nanquantile"]:
                        out = np.full(shape, 7, char)
                        weights = np.ones(a.shape)
                        call(name, a, q, axis=axis, weights=weights, out=out, **kwargs)
                        call(name, a, q, axis=axis, out=out, **kwargs)


def deviations():
    """The dtype of a deviation without dimensions."""
    for char in "?bIlefdFD":
        for a in [np.arange(5, dtype="I"), np.array([0.5, nan, 4])]:
            for keepdims in [False, True]:
                call("nanstd", a, dtype=np.dtype(char), keepdims=keepdims)
                call("nanvar", a, dtype=np.dtype(char), keepdims=keepdims)


def ranges():
    """The numbers in the messages are those of Python, whatever their dtype is, and comparing
    them with NaN is no error."""
    for char in "efdFD":
        for v in [0.1843918412923813, -2998, 1e5, 1e-5, 1]:
            with np.errstate(over="ignore"):
                v = np.dtype(char).type(v)
            for range in [(v, np.inf), (nan, v), (np.abs(v) + 1, v)]:
                call("histogram_bin_edges", np.arange(3.0), bins=2, range=range)
        a = np.array([1, 0.1, np.inf], char)
        call("histogram", a, bins=3)


def numbers_of_bins():
    """`arange` computes the length with floats."""
    a = np.array([-1, 3, -1, 0, 1])
    limit = 2**63
    for n in [limit - 1025, limit - 514, limit - 513, limit - 1]:
        call("histogram_bin_edges", a, bins=n)
        call("histogram", a, bins=n)
    for n in [limit - 513, limit, limit + 1023, limit + 1024, 2 * limit - 1]:
        call("histogram_bin_edges", a, bins=np.uint64(n))
    for range in [(-limit, limit - 1), (-limit // 2, limit // 2), (0, 9.3e18), (0, 1e308)]:
        for method in ["rice", "sqrt", "auto"]:
            call("histogram_bin_edges", a, bins=method, range=range)
    for ndim in [7, 63, 64, 65]:
        call("histogramdd", np.zeros((2, ndim)), bins=1 if ndim > 7 else 1000)


def strides():
    """Medians of masked elements are copies with strides of their own."""
    for shape in [(4, 2, 1, 1), (1, 2, 3, 4), (3, 1, 2)]:
        a = np.arange(np.prod(shape), dtype="f").reshape(shape)
        for b in [a, np.asfortranarray(a), a[::-1]]:
            b = b.copy("K")
            b[0, 0] = nan
            for axis in range(b.ndim):
                for keepdims in [False, True]:
                    call("nanmedian", b, axis=axis, keepdims=keepdims)


byte_orders()
names_of_errors()
assigned()
deviations()
ranges()
numbers_of_bins()
strides()
call.save()
