# `np.errstate(all="print")` uses `eprintln!`, which panics if standard error cannot be
# written (a full disk, a closed pipe). NumPy ignores that.
import os
import sys
import rustynumpy as np

panic = None
stderr = os.dup(2)
os.dup2(os.open("/dev/full", os.O_WRONLY), 2)
try:
    with np.errstate(all="print"):
        np.divide(1.0, 0.0)
except BaseException as error:
    panic = f"{type(error).__name__}: {error}"
os.dup2(stderr, 2)
sys.exit(panic or print("ok"))
