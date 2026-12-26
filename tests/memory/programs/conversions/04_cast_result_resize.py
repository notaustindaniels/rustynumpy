# Writes to freed memory. Python code learns about the result of a cast through `__array_finalize__`
# and can shrink it while the elements are still being converted.
import rustynumpy as np

new = []


class Array(np.ndarray):
    def __array_finalize__(self, obj):
        new.append(self)


class Number:
    def __float__(self):
        if new:
            try:
                new.pop().resize(0)
            except (ValueError, BufferError):
                pass  # The array is in use.
        return 1.0


a = np.array([Number() for i in range(1000)], dtype=object).view(Array)
new.clear()
result = a.astype(float)
assert result.shape in ((0,), (1000,))
print("ok")
