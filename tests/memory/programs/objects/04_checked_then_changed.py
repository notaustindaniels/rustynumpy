# Arrays that were checked before a later argument is converted, although the conversion can change them.
# `standard_gamma(shape, out=a)` writes behind `a` (random/draw.rs plan), `random(size, out=a)` as well
# (check_output); `a.argpartition(kth)` reads behind it, since it combines the old dtype with the new shape
# (index/select.rs); `correlate(a, v)` keeps `a` while `v` is converted (products.rs operands).
# (With arguments: only these cases.)
import sys, warnings
import rustynumpy as np

warnings.simplefilter("ignore", DeprecationWarning)

class Argument:
    def __init__(self, value, change=lambda: setattr(a, "dtype", "i1"), calls=1):
        self.value, self.change, self.calls = value, change, calls
    def convert(self):
        self.calls -= 1
        if self.calls == 0:
            self.change()
        return self.value
    def __array__(self, dtype=None, copy=None):
        return np.array(self.convert())
    def __float__(self):
        return self.convert()
    def __iter__(self):
        return iter(self.convert())

def standard_gamma():
    np.random.default_rng(1).standard_gamma(Argument(1.0), out=a)

def random():
    np.random.default_rng(1).random(Argument((800,)), out=a)

def argpartition():
    a.argpartition(Argument(1))

def correlate():
    np.correlate(a, Argument([1.0] * 100, change=lambda: setattr(a, "shape", (1, 100)), calls=2))

cases = [standard_gamma, random, argpartition, correlate]
for case in [c for c in cases if c.__name__ in sys.argv[1:]] or cases:
    a = np.ones(100)
    try:
        case()
    except (TypeError, ValueError, RuntimeError):
        pass
del a
print("ok")
