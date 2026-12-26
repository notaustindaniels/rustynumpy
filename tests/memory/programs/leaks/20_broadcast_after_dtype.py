# Memory: the same as 19 in `np.broadcast`, which uses such iterators, when reading.
import warnings
import rustynumpy as np

warnings.simplefilter("ignore")
a = np.ones(10, "i8")
both = np.broadcast(a, 1)
a.dtype = "S80"
try:
    items = [x for x, _ in both]
    assert items == [1] * 10 or items == [a[0]], items
except (IndexError, RuntimeError, ValueError) as error:
    print(error)
print("ok")
