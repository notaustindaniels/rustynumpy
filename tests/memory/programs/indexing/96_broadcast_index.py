"""Converting or validating an index must not expand a zero stride."""

import faulthandler
import sys

import rustynumpy as np

faulthandler.dump_traceback_later(20, exit=True)
count = sys.maxsize // 4 + 1
indices = np.broadcast_to(np.int8(0), (count,))
try:
    np.empty((1, 8, 0))[indices] = 1
except ValueError as exc:
    assert str(exc) == "advanced indexing operation result is too large"
else:
    raise AssertionError("the nonempty prefix of the result shape overflows")

# This selection fits. There is no reason to validate the same index count times.
np.empty((1, 0))[indices] = 1
print("ok")
