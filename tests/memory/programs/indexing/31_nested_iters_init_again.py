# The outer one of two nested iterators sets the data pointers of the inner one whenever it moves. If that was
# initialised again in the meantime, it iterates over another number of elements, starting from this address.
import rustynumpy as np

a = np.arange(6).reshape(2, 3)
outer, inner = np.nested_iters(a, [[0], [1]])
inner.close()
try:
    inner.__init__(np.arange(1000))
except ValueError:
    pass  # refusing it is right
else:
    outer.iternext()
    assert [int(x) for x in inner] == list(range(1000))
print("ok")
