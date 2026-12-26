"""Classes that take part in calls of ufuncs: ``__array_ufunc__``, ``__array_wrap__`` and others."""

import values as v
from areas.operators import ARITHMETIC, COMPARISONS

# Some define `C`, others `C` and `D`.
CLASSES = [
    """
class C:
    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        return ufunc.__name__, method, [type(x) for x in inputs], kwargs
""",
    """
class C:
    __array_ufunc__ = None
    def __add__(self, other): return 'add'
    def __radd__(self, other): return 'radd'
    def __eq__(self, other): return 'eq'
    def __lt__(self, other): return 'lt'
    def __rmatmul__(self, other): return 'rmatmul'
""",
    """
class C:
    __array_priority__ = {priority}
    def __add__(self, other): return 'add'
    def __radd__(self, other): return 'radd'
    def __rsub__(self, other): return 'rsub'
    def __iadd__(self, other): return 'iadd'
    def __rdivmod__(self, other): return 'rdivmod'
    def __rpow__(self, other): return 'rpow'
    def __gt__(self, other): return 'gt'
""",
    """
class C:
    __array_priority__ = {priority}
    def __array__(self, dtype=None, copy=None):
        return np.array([1, 2], dtype)
    def __array_wrap__(self, array, context=None, return_scalar=False):
        print(array, context and (context[0], len(context[1]), context[2]), return_scalar)
        return ('wrapped', array)
""",
    """
class C:
    def __array__(self, dtype=None, copy=None):
        return np.array([1.5, 2])
""",
    """
class C:
    def __array__(self):
        return np.array(3)
    def __array_wrap__(self, array):
        return 'wrapped'
""",
    """
class C(np.ndarray):
    __array_priority__ = {priority}
    def __array_finalize__(self, obj):
        self.info = getattr(obj, 'info', 0) + 1
""",
    """
class C(np.ndarray):
    def __array_wrap__(self, array, context=None, return_scalar=False):
        print(type(array), context and context[2], return_scalar)
        return super().__array_wrap__(array, context, return_scalar)
""",
    """
class C(np.ndarray):
    def __array_ufunc__(self, ufunc, method, *inputs, out=None, **kwargs):
        inputs = [np.asarray(x) if isinstance(x, C) else x for x in inputs]
        if out is not None:
            kwargs['out'] = tuple(np.asarray(x) if isinstance(x, C) else x for x in out)
        result = getattr(ufunc, method)(*inputs, **kwargs)
        return result if method == 'at' else ('C', result)
""",
    """
class C(np.ndarray):
    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        print(ufunc.__name__, method, sorted(kwargs))
        return super().__array_ufunc__(ufunc, method, *inputs, **kwargs)
""",
    """
class C(np.ndarray):
    __array_ufunc__ = None
    def __radd__(self, other): return 'radd'
""",
    """
class C(np.ndarray):
    def __add__(self, other): return 'add'
    def __rmul__(self, other): return 'rmul'
    def __eq__(self, other): return 'eq'
""",
    """
class C(np.float64):
    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        return 'C', method
""",
    """
class C({scalar}):
    __array_priority__ = {priority}
""",
    """
class C({scalar}):
    def __radd__(self, other): return 'radd'
    def __mul__(self, other): return 'mul'
    def __lt__(self, other): return 'lt'
""",
    """
class D(np.ndarray):
    pass
class C(D):
    __array_priority__ = {priority}
""",
]
# With these, every call of a ufunc is an error.
REFUSING = [
    """
class C:
    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        print('C', method)
        return NotImplemented
""",
    """
class D:
    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        print('D')
        return NotImplemented
class C(D):
    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        print('C')
        return NotImplemented
""",
    """
class C:
    __array_ufunc__ = None
""",
    """
class C:
    def __array_ufunc__(self, *args, **kwargs):
        raise KeyError('no')
""",
]

SCALARS = ["np.float64", "np.int8", "np.float32", "np.complex64", "float", "int", "np.str_", "np.uint64"]
CALLS = [
    "np.add(c, a)", "np.add(a, c)", "np.add(c, c)", "np.subtract(a, 1, c)", "np.add(a, a, out=c)",
    "np.add(a, a, out=(c,))", "np.add(a, a, where=c)", "np.add(a, c, out=a, where=c)", "np.sin(c)",
    "np.sin(a, c)", "np.divmod(a, c)", "np.divmod(a, 2, out=(None, c))", "np.modf(c)",
    "np.add(c, 1, dtype='f4')", "np.add(c, 1, sig='dd->d')", "np.add(c, 1, signature='ii->i')",
    "np.add(c, 1, casting='unsafe', order='F', subok=False)", "np.add(c, 1, out=...)",
    "np.add(c, 1, spam=2)", "np.add(c)", "np.add(c, 1, out=None)", "np.add(c, 1, None)",
    "np.add.reduce(c)", "np.add.reduce(c, 0)", "np.add.reduce(c, axis=None, keepdims=True)",
    "np.add.reduce(c, 0, None, None, False, 5, True)", "np.add.reduce(c, 0, None, a)",
    "np.add.reduce(a, 0, None, c)", "np.add.reduce(a, out=c)", "np.add.reduce(a, where=c)",
    "np.add.reduce(c, initial=np._NoValue)", "np.add.reduce(c, initial=3)", "np.add.reduce(a, initial=c)",
    "np.add.accumulate(c)", "np.add.accumulate(c, 0, 'f8', a)", "np.add.accumulate(a, out=c)",
    "np.add.reduceat(c, [0, 1])", "np.add.reduceat(a, c)", "np.add.reduceat(a, [0], out=(c,))",
    "np.add.outer(c, a)", "np.add.outer(a, c)", "np.add.outer(a, a, out=c)", "np.add.at(c, [0], 1)",
    "np.add.at(a, c, 1)", "np.add.at(a, [0], c)", "np.matmul(a, c)", "np.matmul(c, a, axes=[0, 0, ()])",
    "np.vecdot(c, a, axis=0)", "np.equal(c, a)", "np.isnan(c)", "np.maximum(c, a)",
    "np._core.umath.clip(c, 0, 1)", "np.linalg.det(c)", "np.sum(c)", "np.max(c, axis=0)",
    "np.frompyfunc(lambda x, y: x, 2, 1)(c, a)", "np.vectorize(lambda x: x)(c)",
]  # fmt: skip
OPERATORS = [*ARITHMETIC, "+", "-", "*", "@", *COMPARISONS]


def case(rng):
    template = v.mostly(rng, CLASSES, REFUSING)
    priority = v.mostly(rng, ["-1", "0", "1", "15", "1000"], ["'a'"])
    definition = template.strip().replace("{priority}", priority)
    definition = definition.replace("{scalar}", rng.choice(SCALARS))
    shape = rng.choice([(2,), (2,), (2, 2), (), (0,), (3,)])
    dtype = rng.choice(["f8", "f8", "i8", "f4", "i2", "?", "c8", "O"])
    # Small numbers, whose products are exact.
    if "np.ndarray" in definition:
        c = f"{v.exact(rng, rng.choice([dtype, dtype, 'f8', 'i4', '?']), shape)}.view(C)"
    elif "class C(np.float64)" in definition or "{scalar}" in template:
        c = "C(2)"
    else:
        c = "C()"
    a = v.exact(rng, dtype, shape, 0.3)
    chosen = rng.random()
    if chosen < 0.1:
        a = rng.choice(["np.float64(1.5)", "np.int8(3)", "np.True_", "2", "1.5", "[1, 2]", "np.str_('a')"])
    elif chosen < 0.15:
        a = "D()" if "class D:" in definition else f"{a}.view(np.matrix)"
    before = f"{definition}\na, c = {a}, {c}\n"
    # A class without `__array_ufunc__` only takes part in operators.
    if rng.random() < (0.1 if "__array_ufunc__ = None" in definition else 0.55):
        return f"{before}{rng.choice(CALLS)}  # ulps: 1"
    operator = rng.choice(OPERATORS)
    left, right = rng.choice([("a", "c"), ("c", "a"), ("a", "c"), ("c", "c")])
    chosen = rng.random()
    if chosen < 0.1:
        return before + rng.choice(["-c", "+c", "abs(c)", "~c", "c ** 2", "c ** 0.5", "bool(c)", "len(c)"])
    if chosen < 0.15:
        return before + f"divmod({left}, {right})"
    if chosen < 0.35 and operator not in COMPARISONS:
        return before + f"{left} {operator}= {right}\n{left}  # ulps: 1"
    return before + f"{left} {operator} {right}  # ulps: 1"
