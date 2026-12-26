# Memory: `np.nditer` allocates an output, and makes an array of the class of the inputs
# around it (iter/nditer.rs, `output`). `__array_finalize__` runs then, and can give the
# array other memory with `__setstate__`. Only the shape is compared afterwards, but the
# iterator goes on writing to the old memory, which is freed.
import rustynumpy as np


class Sub(np.ndarray):
    __array_priority__ = 10

    def __array_finalize__(self, parent):
        if active and self.base is None:
            self.__setstate__((1, self.shape, np.dtype("i1"), False, bytes(self.size)))


active = False
a = np.arange(1000.0).view(Sub)
active = True
try:
    it = np.nditer([a, None], ["external_loop"], [["readonly"], ["writeonly", "allocate"]])
    for x, y in it:
        y[...] = x
    assert it.operands[1].shape == (1000,)
except (RuntimeError, ValueError) as error:
    print(error)
print("ok")
