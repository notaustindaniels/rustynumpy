# Abort: releasing an object array releases its elements, and so on: each level of nested
# arrays needs its own piece of the C stack (array/object.rs, dealloc). Lists, tuples and
# dicts have a limit for this (the "trashcan").
import rustynumpy as np

a = None
for _ in range(100_000):
    outer = np.empty(1, object)
    outer[0] = a
    a = outer
del a, outer
print("ok")
