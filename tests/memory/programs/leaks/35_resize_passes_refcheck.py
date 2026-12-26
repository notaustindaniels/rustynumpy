# Memory: the same as 23 with the reference check of `resize`, which is on by default. It counts
# references, but `a[:] = value` has none of its own while it calls `value.__float__`
# (array/shape.rs, `check_references`), so that the memory is released under its feet.
# NumPy has made a view of the array by then, and refuses to resize it.
import rustynumpy as np

arrays = [np.zeros(1000)]


class Value:
    def __float__(self):
        try:
            arrays.pop().resize(0)
        except ValueError:
            print("refused")
        return 1.0


arrays[0][:] = Value()
print("ok")
