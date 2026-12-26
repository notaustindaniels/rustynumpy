# Memory: the arrays that `np.nditer` gives out are views of its buffers, and keep the
# iterator alive for that. `close()` leaves the buffers alone, but a closed iterator can be
# initialised again (iter/nditer.rs, `install`). That frees the old buffers, and also the
# copies and outputs that the old iterator has made.
import rustynumpy as np

a = np.arange(1000, dtype=">i4")
it = np.nditer(a, flags=["buffered", "external_loop"], op_dtypes=["<i4"], buffersize=100)
view = it[0]
it.close()
try:
    it.__init__(np.arange(3))
except ValueError as error:  # "Iterator was already initialized"
    print(error)
assert view.tolist() == list(range(100))
print("ok")
