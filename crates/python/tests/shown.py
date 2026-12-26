"""Results of NumPy calls as plain Python data that says everything about them, for comparisons
between two processes. Runs with both libraries and imports neither."""

import re
import sys
import types
import warnings


def show(x, seen=()):
    """Plain data for `x`: for arrays everything that can be seen from outside."""
    if any(x is s for s in seen):
        return "<recursion>"
    seen = (*seen, x)
    kind = type(x)
    if kind in (type(None), bool, int, float, complex, str, bytes, type(...)):
        return repr(x)
    if kind in (tuple, list):
        return [kind.__name__, *(show(i, seen) for i in x)]
    if kind is dict:
        return ["dict", *((show(k, seen), show(v, seen)) for k, v in x.items())]
    if kind is memoryview:
        return ["memoryview", x.format, x.shape, x.strides, x.itemsize, x.readonly, x.tobytes()]
    numpy = numpy_of(x)
    if numpy == "ndarray":
        return show_array(x, seen)
    if numpy == "dtype" and x.char in "gG":
        return ["dtype", x.char]  # `longdouble` has 64 bits here.
    if numpy == "dtype":
        return ["dtype", x.str, repr(x.descr) if x.names is not None else x.char, x.itemsize,
                x.alignment, x.isalignedstruct]
    if numpy == "generic":
        name = [kind.__module__, kind.__qualname__]
        if x.dtype.char in "gG":
            return ["scalar", *name, show(x.dtype), rounded(x)]
        if x.dtype.kind in "fc" and x != x:
            # The sign of NaN depends on how the compiler orders operands.
            content = [None if part != part else part.tobytes() for part in (x.real, x.imag)]
        else:
            content = show(x.item(), seen) if x.dtype.hasobject else x.tobytes()
        return ["scalar", *name, show(x.dtype), content, repr(x)]
    if numpy == "flagsobj":
        return repr(x)
    if isinstance(x, type):
        return ["type", x.__module__, x.__qualname__]
    if isinstance(x, (types.GenericAlias, slice, range, set, frozenset)):
        return repr(x)
    if kind.__module__ in ("datetime", "decimal"):
        return repr(x)
    return ["object", kind.__qualname__]


def numpy_of(x):
    """The name of NumPy's own class that `x` is an instance of."""
    for cls in type(x).__mro__:
        if cls.__module__.split(".")[0] == "numpy" and cls.__name__ in (
            "ndarray", "generic", "flagsobj", "dtype"
        ):
            return cls.__name__
    return None


def rounded(x):
    """The values of `longdouble` in double precision."""
    return repr(x.astype("D" if x.dtype.char == "G" else "d").tolist())


def show_array(x, seen):
    dtype = x.dtype
    if dtype.hasobject:
        content = [show(i, seen) for i in x.ravel().tolist()]
    elif dtype.char in "gG":
        content = rounded(x)
    else:
        content = x.tobytes()
    flags = x.flags
    facts = [flags[n] for n in ("C", "F", "W", "A", "X")]
    return [type(x).__name__, show(dtype), x.shape, strides(x), facts, content]


def strides(x):
    """Those that matter: NumPy leaves the others to chance in some places."""
    if x.dtype.char in "gG":
        return None
    return tuple(s if n > 1 and x.size else None for n, s in zip(x.shape, x.strides))


def message(error):
    """Its text without addresses, which differ each time."""
    return re.sub("0x[0-9a-f]+", "0x...", str(error))


def observe(function, *args):
    """What a call returns or raises, and its warnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result = ("value", show(function(*args)))
        except Exception as e:
            cause = e.__cause__ and (type(e.__cause__).__name__, message(e.__cause__))
            result = ("raises", type(e).__name__, message(e), cause)
    return [result, [(w.category.__name__, str(w.message)) for w in caught]]
