# `dgeqrf` for a matrix without rows allocates work space for all of its columns with
# `vec![..; n]`: a PanicException ("capacity overflow") for 2**62 columns, an abort of the
# process for 2**40. LAPACK returns at once.
import sys
import rustynumpy as np
import rustynumpy.linalg.lapack_lite as lapack_lite

panic = None
for n in 2**62, 2**40:
    try:
        result = lapack_lite.dgeqrf(0, n, np.zeros(4), 1, np.zeros(4), np.zeros(4), n, 0)
        assert result["info"] == 0, result
    except (ValueError, MemoryError, lapack_lite.LapackError):
        pass  # refusing is right as well
    except BaseException as error:
        panic = f"n = {n}: {type(error).__name__}: {error}"
        print(panic, flush=True)
sys.exit(panic or print("ok"))
