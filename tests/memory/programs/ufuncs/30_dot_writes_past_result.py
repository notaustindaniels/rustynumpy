# WRITES past the end of the result. `np.dot` computes the shape of the result, creates it,
# which runs `__array_finalize__` of the subclass, and only then looks at the operands'
# shapes to do the calculation. The hook has given `a` another shape in between: 8 numbers
# are written to a result that has room for 2.
import warnings
import rustynumpy as np

warnings.simplefilter("ignore")  # setting a shape is deprecated


class Sub(np.ndarray):
    def __array_finalize__(self, obj):
        if self.shape == (2,):
            a.shape = (8, 2)


a = np.ones((2, 8)).view(Sub)
b = np.ones(8)
try:
    r = np.dot(a, b)
    assert r.tolist() == [8, 8], r
except ValueError:
    pass  # refusing is right as well
print("ok")
