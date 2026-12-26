# `np.linalg.qr` of a matrix without rows, but with many columns, aborts the process:
# LAPACK's work space is allocated with `vec![..; n]`, which does not return if the memory
# is not there. NumPy raises MemoryError.
import rustynumpy as np

try:
    q, r = np.linalg.qr(np.empty((0, 2**42)))
    assert r.shape == (0, 2**42)
except MemoryError:
    pass
print("ok")
