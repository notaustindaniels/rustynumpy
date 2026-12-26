# Memory: `Generator.normal(loc, scale, size)` takes the strides of `loc`, converts `size`, and
# then takes the address of the elements of `loc` (random/draw.rs, `plan` and `draw`). If the
# conversion exchanges the memory of `loc` for a smaller one, 1000 numbers are read from an
# array with one element.
import rustynumpy as np


class Size:
    def __index__(self):
        try:
            loc.__setstate__(np.ones(1).__reduce__()[2])
        except ValueError as error:  # the array is in use
            print(error)
        return 1


loc = np.ones(1000)
try:
    result = np.random.default_rng(1).normal(loc, 0.0, size=(Size(), 1000))
    assert result.shape == (1, 1000) and (result == 1).all(), result
except (RuntimeError, ValueError) as error:
    print(error)
print("ok")
