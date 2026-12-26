# `axis` is allowed for generalized ufuncs with a single core dimension. The check counts
# the names in the signature, so that `(m,m)->(m,m)` passes, although its operands have two
# core axes. The map of the iterator's axes then has a place too few: "index out of bounds"
# in gufunc.rs. (NumPy has the same mistake and reads an uninitialised number.)
import sys
import rustynumpy as np
from rustynumpy.linalg import _umath_linalg

a = np.stack([2 * np.eye(3)] * 2)
panic = None
for ufunc in _umath_linalg.inv, _umath_linalg.det, _umath_linalg.eigh_lo:
    for keywords in {}, {"keepdims": True}:
        for axis in -1, -2, 0, 1, 2:
            try:
                ufunc(a, axis=axis, **keywords)
            except (ValueError, TypeError):
                pass  # refusing is right
            except BaseException as error:
                panic = f"{ufunc.__name__} axis={axis} {keywords}: {type(error).__name__}: {error}"
                print(panic)
sys.exit(panic or print("ok"))
