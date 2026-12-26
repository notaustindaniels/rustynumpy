# Reads freed memory, without anything unusual: the array refers to the object with the `__buffer__`
# method, but the memory belongs to what the memoryview was made of, and nobody keeps that alive.
# np.asarray does this right.
import rustynumpy as np


class Data:
    def __buffer__(self, flags):
        return memoryview(bytearray(100_000))


a = np.frombuffer(Data(), "u1")
assert a.sum() == 0
print("ok")
