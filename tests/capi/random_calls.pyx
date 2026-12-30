# cython: language_level=3
"""External callers of random/_common and _bounded_integers."""

from libc.stdint cimport int64_t, uint64_t
cimport numpy as np
import numpy as np
from numpy.random cimport BitGenerator, bitgen_t
from numpy.random cimport _common as common
from numpy.random._bounded_integers cimport _rand_uint16, _rand_int64, _rand_bool


cdef double linear(void *state, double a, double b) noexcept nogil:
    return a + 2*b

cdef double three(void *state, double a, double b, double c) noexcept nogil:
    return a + b - c

cdef float square(bitgen_t *state, float x) noexcept nogil:
    return x*x

cdef int64_t product(void *state, double a, uint64_t b) noexcept nogil:
    return <int64_t>a * <int64_t>b

cdef int64_t add(void *state, int64_t a, int64_t b, int64_t c) noexcept nogil:
    return a + b + c

cdef void fill64(bitgen_t *state, np.npy_intp n, double *out) noexcept nogil:
    for i in range(n):
        out[i] = state.next_double(state.state)

cdef void fill32(bitgen_t *state, np.npy_intp n, float *out) noexcept nogil:
    for i in range(n):
        out[i] = <float>state.next_double(state.state)

cdef double uniform(void *ptr) noexcept nogil:
    cdef bitgen_t *state = <bitgen_t *>ptr
    return state.next_double(state.state)


def exercise(BitGenerator gen):
    cdef bitgen_t *g = &gen._bitgen
    lock = gen.lock
    cdef common.constraint_type pos = common.CONS_POSITIVE
    cdef common.constraint_type free = common.CONS_NONE
    cdef double weights[4]
    weights[:] = [1.0, 2.0, -0.5, 0.5]
    assert common.kahan_sum(weights, 4) == 3.0
    assert common.MAXSIZE == (1 << 63) - 1
    assert common.POISSON_LAM_MAX > 1e18 and common.LEGACY_POISSON_LAM_MAX > 1e9
    assert common.check_constraint(<double>1.2, "x", pos) == 0
    assert common.check_constraint(<int64_t>2, "y", pos) == 0
    assert common.check_array_constraint(np.array([0.25, 0.5]), "p", common.CONS_BOUNDED_0_1) == 0
    try:
        common.check_array_constraint(np.array([0.25, -1.]), "p", common.CONS_BOUNDED_0_1)
    except ValueError:
        pass
    else:
        raise AssertionError("accepted a negative probability")
    assert common.wrap_int(-3, 5) == 29
    assert common.int_to_array((1 << 65) + 3, "x", 128, 32).tolist() == [3, 0, 2, 0]
    assert common.int_to_array([4, 5], "x", 128, 64).tolist() == [4, 5]
    assert common.prepare_ctypes(g).state_address == <size_t>g.state
    common.validate_output_shape((4,), np.empty(4))
    a = np.array([1., 2.])
    b = np.array([[3.], [4.]])
    c = np.array([5., 6.])
    supplied = np.full((2, 2), -1.0)
    result = common.cont(<void *>linear, g, None, lock, 2, a, "a", pos, b, "b", pos,
                         None, "", free, supplied)
    # Upstream cont_broadcast_2 allocates a fresh result.
    assert result is not supplied
    np.testing.assert_array_equal(supplied, -1.)
    np.testing.assert_array_equal(result, a + 2*b)
    assert common.cont(<void *>linear, g, None, lock, 2, 1., "a", pos, 2., "b", pos,
                       None, "", free, supplied) is supplied
    np.testing.assert_array_equal(supplied, 5.)
    np.testing.assert_array_equal(common.cont_f(<void *>square, g, None, lock,
                                  a, "x", pos, None), a*a)
    np.testing.assert_array_equal(common.cont_broadcast_3(<void *>three, g, None, lock,
        a, "a", free, b, "b", free, c, "c", free), a + b - c)
    assert common.disc(<void *>product, g, None, lock, 1, 1, 7., "a", pos,
                    5, "b", pos, None, "", free) == 35
    i, j, k = a.astype("i8"), b.astype("i8"), c.astype("i8")
    np.testing.assert_array_equal(common.discrete_broadcast_iii(<void *>add, g, None,
        lock, i, "i", free, j, "j", free, k, "k", free), i+j+k)
    out = np.empty((2, 5), dtype=np.float32)
    assert common.float_fill(<void *>fill32, g, None, lock, out) is out
    samples = [out, common.double_fill(<void *>fill64, g, (3, 5), lock, None),
        common.float_fill_from_double(<void *>uniform, g, 7, lock, None),
        _rand_uint16(8, 299, 17, False, True, g, lock),
        _rand_int64(-9, 273, (3, 9), True, False, g, lock),
        _rand_bool(0, 2, 51, False, False, g, lock),
        common.random_raw(g, lock, (5,), True)]
    common.benchmark(g, lock, 13, "double")
    return [s.tobytes().hex() for s in samples] + [str(common.random_raw(g, lock, None, True))]
