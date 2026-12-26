# Memory: the iterators of `np.nested_iters` are linked. When the outer one moves, it tells
# the inner one where its elements are now (iter/nditer.rs, `move_children`). The inner one
# can have been closed and initialised again with another array. Then it walks over the
# memory of the outer one's array with the shape of its own. With another number of
# operands, there is a panic instead (core/src/nditer/control.rs).
import rustynumpy as np

a = np.zeros((2, 3), "i8")
outer, inner = np.nested_iters(a, [[0], [1]])
inner.close()
b = np.full(1000, 7)
try:
    inner.__init__(b)
except ValueError as error:  # "Iterator was already initialized"
    print(error)
else:
    outer.iternext()
    values = [int(x) for x in inner]
    assert values == [7] * 1000, values[:10]
print("ok")
