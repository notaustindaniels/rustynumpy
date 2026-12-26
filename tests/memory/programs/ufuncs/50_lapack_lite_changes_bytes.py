# The functions of `lapack_lite` write to arrays that are read-only: here an immutable
# `bytes` object gets a new value (NumPy does the same).
import rustynumpy as np
import rustynumpy.linalg.lapack_lite as lapack_lite

constant = bytes(range(32))
before = bytearray(constant)
work = np.frombuffer(constant, "f8")
assert not work.flags.writeable
try:
    lapack_lite.dgeqrf(2, 2, np.zeros(4), 2, np.zeros(2), work, 4, 0)
except (ValueError, TypeError, lapack_lite.LapackError):
    pass  # refusing is right
assert constant == before, constant
print("ok")
