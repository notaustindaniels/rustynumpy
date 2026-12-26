# A closed nditer can be initialised again, which frees the buffers of the first iteration. Arrays that refer to
# them are still there: they only keep the iterator object alive.
import rustynumpy as np

it = np.nditer(np.arange(1000), ["buffered", "external_loop"], op_dtypes=["f8"], casting="unsafe")
values = it.value
it.close()
try:
    it.__init__(np.arange(3))
except ValueError:
    pass  # refusing it is right
assert values[:3].tolist() == [0, 1, 2], values[:3]
print("ok")
