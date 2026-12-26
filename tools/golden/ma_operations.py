"""Steps for the functions and operators of masked arrays, on top of those of `ma_scenario`. The
interpreter in Rust is `crates/ma/tests/operations/mod.rs`. The names of the steps are

    f.sum               the function `np.ma.sum`
    f.add.reduce        a method of the function object `np.ma.add`
    m.sum               the method or property `sum` of the register
    np.add              the ufunc of NumPy, with masked arrays among the operands
    b.add, r.add        an operator with the register on the left or on the right
    i.add               the operator that changes the register
"""

import operator

import golden  # noqa: F401
import ma_scenario
import numpy as np
from numpy import ma

BOOLS = ("allclose", "allequal", "iscontiguous")
IN_PLACE = {"and": "iand", "or": "ior", "xor": "ixor"}


def _describe_all(v):
    """Several arrays, for `describe`."""
    if isinstance(v, (tuple, list)) and all(isinstance(i, np.ndarray) for i in v):
        return [ma_scenario.describe(i) for i in v]
    return v


def _with_handles(f, handles):
    """Call `f` as if the arguments were handles, as in Rust. A default fill value that NumPy looks
    up and stores in an argument is not stored there. After a function with `out`, the array to go
    on with is the result, if `handles`."""

    def arrays(v):
        if type(v) is ma.MaskedArray:
            yield v
        elif isinstance(v, (tuple, list)):
            for i in v:
                yield from arrays(i)

    def run(x, *args, **kwargs):
        unset = [a for a in arrays((*args, *kwargs.values())) if a._fill_value is None and a is not x]
        out = kwargs.get("out")
        try:
            result = f(x, *args, **kwargs)
            if handles and type(out) is ma.MaskedArray and type(result) is ma.MaskedArray:
                for name in ("_mask", "_fill_value", "_hardmask", "_sharedmask"):
                    setattr(out, name, getattr(result, name))
            return result
        finally:
            for a in unset:
                if a is not out:
                    a._fill_value = None

    return run


def _function(name):
    f = ma
    for part in name.split("."):
        f = getattr(f, part) if hasattr(f, part) else getattr(ma.core, part)
    if name == "fromfunction":
        return lambda x, *args, **kwargs: f(lambda i, j: i + j, *args, **kwargs)

    def run(x, *args, **kwargs):
        out = f(*args, **kwargs)
        if name.startswith("empty"):
            out._data[...] = np.zeros((), out.dtype)  # there could be anything
        if name == "count":
            return np.asarray(out)
        return bool(out) if name in BOOLS else _describe_all(out)

    return run


def _method(name):
    def run(x, *args, **kwargs):
        v = getattr(x, name)
        return _describe_all(v(*args, **kwargs) if callable(v) else v)

    return run


def _numpy(name):
    f = getattr(np, name)
    return lambda x, *args, **kwargs: _describe_all(f(*args, **kwargs))


def _in_place(name):
    f = getattr(operator, IN_PLACE.get(name, "i" + name))

    def run(x, v):
        out = f(x, v)
        assert out is x, "the operator made a new array"

    return run


class Operations(dict):
    def __missing__(self, op):
        kind, _, name = op.partition(".")
        name_ = {"and": "and_", "or": "or_"}.get(name, name)
        if kind == "f":
            run = _function(name)
        elif kind == "m":
            run = _method(name)
        elif kind == "np":
            run = _numpy(name)
        elif kind == "b":
            run = lambda x, *v: getattr(operator, name_)(x, *v)  # noqa: E731
        elif kind == "r":
            run = lambda x, v: getattr(operator, name_)(v, x)  # noqa: E731
        elif kind == "i":
            run = _in_place(name)
        else:
            raise KeyError(op)
        self[op] = run = _with_handles(run, not op.endswith(("compress", "trace")))
        return run


class Makers(tuple):
    def __contains__(self, op):
        return op.startswith(("f.", "np.")) or tuple.__contains__(self, op)


ma_scenario.OPS = Operations(ma_scenario.OPS)
ma_scenario.MAKERS = Makers(ma_scenario.MAKERS)
