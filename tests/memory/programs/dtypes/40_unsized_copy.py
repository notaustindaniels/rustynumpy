# A field with zero-width strings grows to one character on a copy.
# The strides of the old view are not those of the new allocation.
import tempfile
from pathlib import Path

import rustynumpy as np

with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "buffer"
    path.write_bytes(bytes(range(48)))
    for dtype, copied in [("S0", "S1"), ("<U0", "<U1"), (">U0", ">U1")]:
        field = np.zeros((2, 3), dtype="i4").getfield(dtype)
        assert field.itemsize == 0
        for view in (field, field.T):
            for order in "CFA":
                a = view.reshape((-1, 1), order=order, copy=True)
                assert a.shape == (6, 1) and a.dtype == np.dtype(copied)
                assert a.strides[0] == a.itemsize
                assert a.tobytes() == bytes(6 * a.itemsize)
                a[1] = "x"
                assert a[1, 0] != a[0, 0]
        mapped = np.memmap(path, dtype=dtype, mode="r", shape=(2, 3))
        a = np.array(mapped, order="K")
        assert a.dtype == np.dtype(copied) and a.shape == mapped.shape
        assert a.tobytes() == bytes(6 * a.itemsize)
        del mapped
print("ok")
