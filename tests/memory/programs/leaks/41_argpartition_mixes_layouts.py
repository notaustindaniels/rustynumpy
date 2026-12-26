# Memory: `argpartition` takes the dtype of the array, converts `kth`, and then takes the shape
# and the strides of the array (index/select.rs, `argpartition`; `argsort(order=...)` does the
# same). If the conversion changes the dtype of the array, 8000 numbers of 8 bytes are read
# from 8000 bytes.
import warnings
import rustynumpy as np

warnings.simplefilter("ignore")


class Kth:
    def __array__(self, dtype=None, copy=None):
        a.dtype = "S1"
        return np.array(1)


a = np.arange(1000)[::-1].copy()
before = a.copy()
try:
    order = a.argpartition(Kth())
    values = before if order.size == 1000 else a
    assert sorted(order.tolist()) == list(range(values.size)), order
    assert values[order[:2]].tolist() == sorted(values.tolist())[:2], order
except (RuntimeError, ValueError) as error:
    print(error)
print("ok")
