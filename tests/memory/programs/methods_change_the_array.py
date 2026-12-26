"""The methods of the elements of an array change that array: its size, shape, state or elements."""

import warnings

import rustynumpy as np

warnings.simplefilter("ignore")
LENGTH = 200


class Element:
    """Has all methods that an operation can ask for. The first one that is called makes the change."""

    def __init__(self, value):
        self.value = value

    def __bool__(self):
        change()
        return self.value % 2 == 0

    def __lt__(self, other):
        change()
        return self.value < getattr(other, "value", other)

    def __gt__(self, other):
        change()
        return self.value > getattr(other, "value", other)

    def __le__(self, other):
        return not self > other

    def __ge__(self, other):
        return not self < other

    def __eq__(self, other):
        change()
        return self.value == getattr(other, "value", other)

    def __hash__(self):
        change()
        return hash(self.value)

    def __float__(self):
        change()
        return float(self.value)

    def __complex__(self):
        change()
        return complex(self.value)

    def __index__(self):
        change()
        return int(self.value)

    def __str__(self):
        change()
        return str(self.value)

    def __bytes__(self):
        change()
        return b"%d" % self.value

    __int__, __repr__ = __index__, __str__

    def __add__(self, other=0):
        change()
        return Element(self.value + getattr(other, "value", other))

    def __neg__(self):
        return self + -2 * self.value

    def __abs__(self):
        return self + 0

    def __mul__(self, other):
        return self + 1

    def conjugate(self):
        return self + 0

    __radd__ = __sub__ = __rsub__ = __add__
    __rmul__ = __truediv__ = __floordiv__ = __mod__ = __pow__ = __mul__
    __and__ = __or__ = __xor__ = __lshift__ = __rshift__ = __mul__
    __pos__ = __invert__ = sqrt = sin = rint = __abs__


def by_nothing():
    pass


def by_other_elements():
    a[...] = None


def by_less_memory():
    a.resize(1, refcheck=False)


def by_more_memory():
    a.resize(100 * LENGTH, refcheck=False)


def by_another_state():
    a.__setstate__(np.zeros(3).__reduce__()[2])


def by_another_shape():
    a.shape = (a.size, 1, 1)


OPERATIONS = """
    a + 1; a + a; a - a[::-1]; a * 2; -a; abs(a); a == 1; a != a; a < a[::-1]; a & a; ~a; a % 3
    a == a.astype(object); a.sum(); a.prod(); a.max(); a.min(); a.mean(); a.any(); a.all(); a.argmax(); a.argmin()
    a.cumsum(); np.add.accumulate(a); np.add.reduceat(a, [0, 5, 9]); np.add.at(a, [1, 1, 2], 1); np.add.outer(a, a[:3])
    np.maximum(a, a[::-1]); np.fmin(a, a[::-1]); a.clip(1, 5); np.logical_and(a, a); np.logical_or(a, a); np.logical_not(a)
    np.logical_xor(a, a); np.sign(a); np.sin(a); np.sqrt(a); a.round(); np.square(a); a.conj(); np.add(a, 1, out=a)
    np.sort(a); a.sort(); np.sort(a, kind="stable"); a.argsort(); np.argsort(a, kind="stable"); np.lexsort((a, a))
    a.partition(7); a.argpartition(7); np.searchsorted(a, a[3]); np.searchsorted(a, a, sorter=np.arange(a.size))
    a.nonzero(); np.count_nonzero(a); np.where(a, a, a); np.unique(a); np.isin(a, a[:4]); a[a == 3]
    a.astype(float); a.astype(complex); a.astype(int); a.astype(bool); a.astype("S5"); a.astype("U5"); a.astype("T")
    a.astype("i4,f8"); np.array(a, float); a.astype(float, order="F"); np.zeros(a.size)[...] + a.astype("f4")
    np.dot(a, a); np.dot(a, 2); np.vdot(a, a); np.inner(a, a); np.matmul(a, a); np.outer(a[:9], a[:9]); a @ a.reshape(-1, 1)
    np.einsum("i,i", a, a); np.einsum("i->", a); np.correlate(a, a[:3]); np.convolve(a[:5], a, "same")
    str(a); repr(a); a.tolist(); a.tobytes(); a.take([1, 2]); a.repeat(a.astype(int)); np.choose(a.astype(bool), [a, a]); np.bincount(a.astype(int)); np.digitize(a, [1, 2])
    np.zeros(a.size, int)[a[0]]; np.arange(a[5]); np.zeros(3).reshape(a[3], 1); np.full(3, a[1], float); np.linspace(a[1], a[2], 3)
    np.concatenate([a, a], dtype=float, casting="unsafe"); np.stack([a, a]).astype(int); np.putmask(a, a, a); np.place(a, a, [1]); np.copyto(a, a, where=a == 1)
    [x == 1 for x in np.nditer(a, ["refs_ok"], op_dtypes=["O"])]; list(np.nditer(a, ["refs_ok", "buffered"], op_dtypes=["f8"], casting="unsafe"))
    a.flat[a == 1]; list(a.flat); np.array_equal(a, a); np.ptp(a); np.diff(a); np.median(a)
    np.histogram(a, [1, 2, 3]); np.apply_along_axis(np.sum, 0, a); np.vectorize(float)(a); np.frompyfunc(abs, 1, 1)(a)
    a.reshape(10, -1).sum(axis=0); a.reshape(10, -1).max(axis=1); np.sort(a.reshape(10, -1), axis=0); a.reshape(10, -1).T + 1
"""

is_armed = False


def change():
    global is_armed
    if is_armed:
        is_armed = False
        by()


count = 0
for by in by_nothing, by_other_elements, by_less_memory, by_more_memory, by_another_state, by_another_shape:
    for operation in OPERATIONS.replace("\n", ";").split(";"):
        if not operation.strip():
            continue
        operation = compile(operation.strip(), "operation", "eval" if " = " not in operation else "exec")
        a = np.empty(LENGTH, object)
        a[:] = [Element(i % 7) for i in range(LENGTH)]
        is_armed = True
        try:
            result = eval(operation)
        except (ArithmeticError, AttributeError, LookupError, RuntimeError, TypeError, ValueError):
            pass  # as with objects that make no sense for the operation
        else:
            count += not is_armed
            del result
assert count > 300, count
print("ok")
