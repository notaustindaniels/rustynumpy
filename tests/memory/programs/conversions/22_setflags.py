# Frees memory that belongs to a bytes object. `setflags` copies the flags of the array first, then
# calls `__bool__` of its arguments, and writes the copy back if it has to report an error. If
# `__bool__` has called `__setstate__`, the array does not own its memory any more, but the old flags
# say so: the memory is freed with the array.
import rustynumpy as np

a = np.zeros(2000, "u1")


class Truth:
    def __bool__(self):
        a.__setstate__((1, (2000,), np.dtype("u1"), False, bytes(2000)))
        return True


try:
    a.setflags(uic=Truth())
except ValueError:
    pass  # uic can only be set to False.
assert not (a.flags.owndata and a.base is not None)
del a
print("ok")
