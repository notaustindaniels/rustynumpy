# The functions of `lapack_lite` make Rust slices from arrays without looking at their
# alignment, which is undefined behaviour. This build aborts the process at once.
import rustynumpy as np
import rustynumpy.linalg.lapack_lite as lapack_lite

a = np.ndarray(4, "f8", np.zeros(33, "u1"), 1)
assert not a.flags.aligned
a[:] = 1, 2, 3, 4
try:
    lapack_lite.dgeqrf(2, 2, a, 2, np.zeros(2), np.zeros(100), 100, 0)
except (ValueError, TypeError, lapack_lite.LapackError):
    pass  # refusing is right as well
print("ok")
