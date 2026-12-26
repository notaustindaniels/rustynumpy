# `ufunc.at` takes the address of the array and converts the index afterwards, which runs
# Python code that moves the array.
import rustynumpy as np

a = np.ones(1000)


class Index:
    def __index__(self):
        try:
            a.resize(1000000, refcheck=False)
        except (ValueError, BufferError):
            pass  # refusing is right
        return 1


np.add.at(a, Index(), 1.0)
assert a[0] == 1 and a[1] in (1, 2), a
print("ok")
