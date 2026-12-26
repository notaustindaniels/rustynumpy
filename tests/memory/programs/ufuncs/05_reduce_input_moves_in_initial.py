# As 02 for `ufunc.reduce`: `initial` is converted when the address of the array has
# already been taken.
import rustynumpy as np

a = np.ones((10, 1000))


class Initial:
    def __float__(self):
        try:
            a.resize((1000, 1000), refcheck=False)
        except (ValueError, BufferError):
            pass  # refusing is right
        return 1.0


r = np.add.reduce(a, initial=Initial())
assert r[0] == 11, r
print("ok")
