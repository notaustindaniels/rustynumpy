# Shows memory that nobody has written. The reader behind np.loadtxt gets the dtype S0. The array gets
# the dtype S1 (as always when S0 is used for a new array), but the rows are stored with the size of
# the original dtype, 0 bytes, so nothing is written at all. np.loadtxt itself avoids this function
# for S0, so it has to be called directly.
import rustynumpy as np

load = np._core._multiarray_umath._load_from_filelike
result = load(iter(["a", "b"] * 20), dtype=np.dtype("S0"), filelike=False)
print(result.dtype, result.tolist()[:4])
assert set(result.ravel().tolist()) <= {b"", b"a", b"b"}
print("ok")
