# `np.vdot` takes the address of its first argument, then converts the second one (its
# `__array__` is called twice: once for the dtype, once for the data).
import rustynumpy as np

a = np.ones(1000)


class V:
    calls = 0

    def __array__(self, dtype=None, copy=None):
        V.calls += 1
        if V.calls == 2:
            try:
                a.resize(100000, refcheck=False)
            except (ValueError, BufferError):
                pass  # refusing is right
        return np.ones(1000)


try:
    r = np.vdot(a, V())
    assert r == 1000, r
except ValueError:
    pass  # the new shape does not fit
print("ok")
