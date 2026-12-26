"""Scenarios for masked arrays: sequences of operations on named masked arrays ("registers"),
with the state of all of them after every step. `crates/ma/tests/masked_array/scenario.rs` is the
interpreter for the same steps in Rust.

A step is `(op, dest, target, args, kwargs)`: apply `op` to the register `target` and keep the
result as `dest` if it is a masked array. Arguments are plain values, or one of

    R("x")                 the register `x`
    DATA("x"), MASK("x")   its data and its mask as arrays with the same memory
    MASKED, NOMASK         the constants
    L(1, MASKED), T(..)    a list or a tuple with such values in it
"""

import datetime

import golden
import numpy as np
import printing_calls
from numpy import ma

MASKED = {"masked": None}
NOMASK = {"nomask": None}


def R(name):
    return {"ref": name}


def DATA(name):
    return {"data": name}


def MASK(name):
    return {"mask": name}


def L(*items):
    return {"list": list(items)}


def T(*items):
    return {"tuple": list(items)}


def resolve(regs, v):
    """The Python object for an argument. Arrays are copied, as steps change them."""
    if isinstance(v, dict):
        ((kind, x),) = v.items()
        if kind == "ref":
            return regs[x]
        if kind == "data":
            return regs[x]._data
        if kind == "mask":
            return regs[x]._mask
        if kind == "masked":
            return ma.masked
        if kind == "nomask":
            return ma.nomask
        items = [resolve(regs, i) for i in x]
        return items if kind == "list" else tuple(items)
    if type(v) is tuple:
        return tuple(resolve(regs, i) for i in v)
    if isinstance(v, np.ndarray):
        return v.copy("K")
    return v


def snapshot(a):
    # Arrays made from np.void share its memory even with copy=True.
    return np.asarray(a).copy("K").view(np.ndarray)


def describe(v):
    """The parts of a result as things that a golden file can hold."""
    if v is ma.masked:
        return "masked"
    if isinstance(v, ma.core.mvoid):
        kind = "record"
    elif isinstance(v, ma.MaskedArray):
        kind = "array"
    elif isinstance(v, np.ndarray):
        return snapshot(v)
    elif isinstance(v, np.void):
        return snapshot(v)
    else:
        return v
    mask, fill = v._mask, v._fill_value
    return (
        kind,
        snapshot(v._data),
        None if mask is ma.nomask else snapshot(mask),
        None if fill is None else snapshot(fill),
        (bool(v._hardmask), bool(v._sharedmask)),
    )


def describe_mask(m):
    return "nomask" if m is ma.nomask else describe(m)


def describe_list(v):
    """What `tolist` gives: the elements as their `repr`, and tuples as such."""
    if v is None:
        return None
    if type(v) is list:
        return [describe_list(i) for i in v]
    if type(v) is tuple:
        return {"tuple": [describe_list(i) for i in v]}
    if isinstance(v, np.ndarray):
        return {"array": snapshot(v)}
    assert type(v) in (bool, int, float, complex, str, bytes, datetime.date, datetime.datetime, datetime.timedelta), v
    return repr(v)


def _text(f):
    """Make a text with print options: those of `np.printoptions`, `display` and `enabled` for
    `masked_print_option`, `widths` for the class attributes, and `name` for `_baseclass`."""

    def run(x, *args, options=None, display=None, enabled=None, widths=None, name=None):
        old = ma.masked_print_option._display, ma.MaskedArray._print_width, ma.MaskedArray._print_width_1d
        try:
            if display is not None:
                ma.masked_print_option.set_display(display)
            if enabled is not None:
                ma.masked_print_option.enable(enabled)
            if widths is not None:
                ma.MaskedArray._print_width, ma.MaskedArray._print_width_1d = widths
            if name is not None:
                x._baseclass = type(name, (np.ndarray,), {})
            with np.printoptions(**printing_calls.options(options or {})):
                return f(x, *args)
        finally:
            if name is not None:
                x._baseclass = np.ndarray
            ma.masked_print_option._display, ma.MaskedArray._print_width, ma.MaskedArray._print_width_1d = old
            ma.masked_print_option.enable(True)

    return run


def _set(x, name, value):
    setattr(x, name, value)


def _record(x, i, f):
    return f(x[i])


def _nothing(f):
    """Methods that return the array itself."""

    def run(x, *args):
        f(x, *args)

    return run


OPS = {
    "new": lambda x, *a, **k: ma.MaskedArray(*a, **k),
    "ma_array": lambda x, *a, **k: ma.array(*a, **k),
    "asarray": lambda x, *a, **k: ma.asarray(*a, **k),
    "asanyarray": lambda x, *a, **k: ma.asanyarray(*a, **k),
    "ma_copy": lambda x, a: ma.copy(a),
    "getdata": lambda x, a: ma.getdata(a),
    "get": lambda x, i: x[i],
    "set": lambda x, i, v: x.__setitem__(i, v),
    "set_flat": lambda x, v: _set(x, "flat", v),
    "set_mask": lambda x, m: _set(x, "mask", m),
    "write_data": lambda x, i, v: x._data.__setitem__(i, v),
    "write_mask": lambda x, i, v: x._mask.__setitem__(i, v),
    "full_mask": lambda x: ma.getmaskarray(x),
    "recordmask": lambda x: x.recordmask,
    "set_recordmask": lambda x, m: _set(x, "recordmask", m),
    "harden": _nothing(lambda x: x.harden_mask()),
    "soften": _nothing(lambda x: x.soften_mask()),
    "unshare": _nothing(lambda x: x.unshare_mask()),
    "shrink": _nothing(lambda x: x.shrink_mask()),
    "fill_value": lambda x: x.fill_value,
    "set_fill_value": lambda x, v: _set(x, "fill_value", v),
    "ma_set_fill_value": lambda x, v: ma.set_fill_value(x, v),
    "common_fill_value": lambda x, a, b: ma.common_fill_value(a, b),
    "filled": lambda x, *a: x.filled(*a),
    "ma_filled": lambda x, *a: ma.filled(*a),
    "compressed": lambda x: x.compressed(),
    "count": lambda x, *a, **k: x.count(*a, **k),
    "view": lambda x, **k: x.view(**k),
    "set_dtype": lambda x, d: _set(x, "dtype", d),
    "set_shape": lambda x, s: _set(x, "shape", s),
    "copy": lambda x, *a: x.copy(*a),
    "astype": lambda x, *a, **k: x.astype(*a, **k),
    "reshape": lambda x, s, **k: x.reshape(s, **k),
    "ravel": lambda x, *a: x.ravel(*a),
    "resize": lambda x, s: x.resize(s),
    "T": lambda x: x.T,
    "mT": lambda x: x.mT,
    "transpose": lambda x, a: x.transpose(a),
    "swapaxes": lambda x, a, b: x.swapaxes(a, b),
    "squeeze": lambda x, *a: x.squeeze(*a),
    "flatten": lambda x, *a: x.flatten(*a),
    "repeat": lambda x, r, a: x.repeat(r, a),
    "diagonal": lambda x, *a: x.diagonal(*a),
    "record_get": lambda x, i, f: _record(x, i, lambda r: r[f]),
    "record_set": lambda x, i, f, v: _record(x, i, lambda r: r.__setitem__(f, v)),
    "record_filled": lambda x, i, *a: _record(x, i, lambda r: snapshot(r.filled(*a))),
    "record_str": _text(lambda x, i: str(x[i])),
    "record_repr": _text(lambda x, i: repr(x[i])),
    "record_tolist": lambda x, i: describe_list(x[i].tolist()),
    "record_iter": lambda x, i: [describe(v) for v in x[i]],
    "record_len": lambda x, i: len(x[i]),
    "str": _text(str),
    "repr": _text(repr),
    "format": _text(format),
    "format_get": _text(lambda x, i, spec: format(x[i], spec)),
    "tolist": lambda x, *a: describe_list(x.tolist(*a)),
    "tobytes": lambda x, *a: x.tobytes(*a),
    "tofile": lambda x: x.tofile("file"),
    "toflex": lambda x: x.toflex(),
    "torecords": lambda x: x.torecords(),
    "fromflex": lambda x, a: ma.fromflex(a),
    "flatten_structured_array": lambda x, a: ma.flatten_structured_array(a),
    "mvoid": lambda x, *a, **k: ma.mvoid(*a, **k),
    "mvoid_str": lambda x, *a, **k: str(ma.mvoid(*a, **k)),
    "flat_get": lambda x, i: x.flat[i],
    "flat_set": lambda x, i, v: x.flat.__setitem__(i, v),
    "flat_iter": lambda x: [describe(v) for v in x.flat],
    "isMaskedArray": lambda x, a: ma.isMaskedArray(a),
    "mask_where": _nothing(lambda x, c: ma.masked_where(c, x, copy=False)),
    "ma_harden": _nothing(lambda x: ma.harden_mask(x)),
    "ma_soften": _nothing(lambda x: ma.soften_mask(x)),
}
CONSTRUCTORS = [
    "masked_where", "masked_greater", "masked_greater_equal", "masked_less", "masked_less_equal", "masked_equal",
    "masked_not_equal", "masked_inside", "masked_outside", "masked_object", "masked_values", "masked_invalid",
    "fix_invalid",
]  # fmt: skip


def _constructor(name):
    return lambda x, *a, **k: getattr(ma, name)(*a, **k)


OPS |= {name: _constructor(name) for name in CONSTRUCTORS}


def missing(regs, v):
    """Does an argument name a register that does not exist, because its step failed?"""
    if isinstance(v, dict):
        ((kind, x),) = v.items()
        if kind in ("ref", "data", "mask"):
            return x not in regs or (kind == "mask" and regs[x]._mask is ma.nomask)
        return kind in ("list", "tuple") and any(missing(regs, i) for i in x)
    return isinstance(v, tuple) and any(missing(regs, i) for i in v)


# Functions, which have no target.
MAKERS = ("new", "ma_array", "asarray", "asanyarray", "ma_copy", "getdata", "ma_filled", "common_fill_value",
          "fromflex", "flatten_structured_array", "mvoid", "mvoid_str", "isMaskedArray", *CONSTRUCTORS)  # fmt: skip


def step(regs, s):
    """Apply one step. Returns what it gave: a description of the result or of the error."""
    op, dest, target, args, kwargs = s
    if op not in MAKERS and target not in regs or any(missing(regs, a) for a in (*args, *(v for k, v in kwargs.items() if k != "options"))):
        return "no register"
    try:
        args = [resolve(regs, a) for a in args]
        kwargs = {k: v if k == "options" else resolve(regs, v) for k, v in kwargs.items()}
        result = OPS[op](regs.get(target), *args, **kwargs)
        out = describe_mask(result) if op == "recordmask" else describe(result)
    except Exception as e:
        name = golden._exception_name(e)
        if name is None:
            raise
        return ("error", name, str(e))
    if dest is not None and type(result) is ma.MaskedArray:
        regs[dest] = result
    return out


def run(*steps):
    """What every step gave, and the state of all registers after it."""
    regs = {}
    out = []
    for s in steps:
        result = step(regs, s)
        out.append((result, {name: describe(regs[name]) for name in sorted(regs)}))
    return out


def S(op, *args, to=None, on="x", **kwargs):
    """A step."""
    return (op, to, on, args, kwargs)
