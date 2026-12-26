# Panics: "dictionary changed size during iteration". np.loadtxt iterates over the dictionary of
# converters with PyO3's iterator, which panics if the dictionary changes. The `__index__` of a key
# can do that. (The BaseException that comes out of it passes any `except Exception`.)
import rustynumpy as np


class Column:
    def __index__(self):
        converters[1] = float
        return 0


converters = {Column(): float}
try:
    assert np.loadtxt(["1 2"], converters=converters).tolist() == [1.0, 2.0]
except RuntimeError:
    pass  # What Python raises in this case.
print("ok")
