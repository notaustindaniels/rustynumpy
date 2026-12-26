"""Steps for the functions of `numpy.ma.extras`, on top of those of `ma_operations`. The interpreter
in Rust is `crates/ma/tests/operations/extras.rs`. The name of a step is `e.` and the name of the
function. Some take arguments of another kind:

* `e.apply_along_axis` and `e.apply_over_axes` take the name of a function in `LANES` or `AXES`.
  For `"table"`, more arguments follow, which are the results of the calls.
* `e.mr_` takes the entries of the index. `GRID(start, stop, step)` stands for a slice.
"""

import warnings

import golden  # noqa: F401
import ma_operations
import ma_scenario
import numpy as np
from numpy import ma

LANES = {
    "first": lambda r: r[0],
    "second": lambda r: r[1],
    "same": lambda r: r,
    "reversed": lambda r: r[::-1],
    "sum": lambda r: r.sum(),
    "mean": lambda r: r.mean(),
    "outer": lambda r: ma.outer(r, r),
    "greater": lambda r: r > 1,
    "count": lambda r: np.asarray(r.count()),
    "data": lambda r: r.data,
}
AXES = {
    "sum": lambda x, axis: ma.sum(x, axis),
    "max": lambda x, axis: ma.max(x, axis),
    "mean": lambda x, axis: ma.mean(x, axis),
    "cumsum": lambda x, axis: ma.cumsum(x, axis),
    "total": lambda x, axis: ma.sum(x),
    "plain": lambda x, axis: np.asarray(x).sum(axis),
}


def GRID(start, stop, step=None):
    return ("grid", start, stop, step)


def parts(v):
    """The parts of a result as things that a golden file can hold."""
    if isinstance(v, (list, tuple)):
        return [parts(i) for i in v]
    if isinstance(v, slice):
        return slice(*(None if i is None else int(i) for i in (v.start, v.stop, v.step)))
    return ma_scenario.describe(v)


def _table(values):
    values = iter(values)
    return lambda r: next(values)


def _apply_along_axis(name, axis, arr, *table):
    return ma.apply_along_axis(LANES[name] if name != "table" else _table(table), axis, arr)


def _mr(*items):
    with warnings.catch_warnings():
        # Python's class for matrices is not part of the port.
        warnings.simplefilter("ignore", PendingDeprecationWarning)
        return ma.mr_[tuple(slice(*i[1:]) if isinstance(i, tuple) and i[:1] == ("grid",) else i for i in items)]


def _ndenumerate(a, compressed=True):
    return [[list(i), v] for i, v in ma.ndenumerate(a, compressed)]


def _median(*args, **kwargs):
    out = ma.median(*args, **kwargs)
    return np.asarray(out)[()] if type(out) in (int, float) else out


def _zeroed(f):
    """There could be anything in the memory."""

    def run(*args, **kwargs):
        out = f(*args, **kwargs)
        out._data[...] = np.zeros((), out.dtype)
        return out

    return run


FUNCTIONS = {
    "apply_along_axis": _apply_along_axis,
    "apply_over_axes": lambda name, a, axes: ma.apply_over_axes(AXES[name], a, axes),
    "mr_": _mr,
    "ndenumerate": _ndenumerate,
    "median": _median,
    "masked_all": _zeroed(ma.masked_all),
    "masked_all_like": _zeroed(ma.masked_all_like),
}


class Operations(ma_operations.Operations):
    def __missing__(self, op):
        kind, _, name = op.partition(".")
        if kind != "e":
            return super().__missing__(op)
        f = FUNCTIONS.get(name) or getattr(ma, name)

        def run(x, *args, **kwargs):
            into = kwargs.get("out")
            before = (into._mask, into._sharedmask) if isinstance(into, ma.MaskedArray) else None
            try:
                out = f(*args, **kwargs)
            except Exception:
                if before:
                    # A handle that was given for the output keeps its attributes.
                    into._mask, into._sharedmask = before
                raise
            return out if isinstance(out, (np.ndarray, np.generic)) else parts(out)

        self[op] = run = ma_operations._with_handles(run, True)
        return run


class Makers(ma_operations.Makers):
    def __contains__(self, op):
        return op.startswith("e.") or super().__contains__(op)


ma_scenario.OPS = Operations(ma_scenario.OPS)
ma_scenario.MAKERS = Makers(ma_scenario.MAKERS)
