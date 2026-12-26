"""Records and record arrays as values that golden files can hold, shared by the generators for numpy.rec and
numpy.ma.mrecords."""

import golden
import numpy as np


class Records(golden.Golden):
    """`KeyError` with its argument as the message, which Python shows as a literal."""

    def case(self, op, fn, /, *args, **kwargs):
        def run(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except KeyError as e:
                raise type("KeyError", (KeyError,), {"__str__": lambda e: str(e.args[0])})(*e.args) from None

        return super().case(op, run, *args, **kwargs)


def plain_dtype(dt):
    """The dtype without the type np.record, also inside."""
    if dt.subdtype is not None:
        base, shape = dt.subdtype
        return np.dtype((plain_dtype(base), shape))
    if dt.names is None:
        return np.dtype(f"V{dt.itemsize}") if dt.type is np.record else dt
    fields = [dt.fields[n] for n in dt.names]
    if any(plain_dtype(f[0]).type is not f[0].type or "record" in repr(f[0]) for f in fields):
        spec = {
            "names": list(dt.names),
            "formats": [plain_dtype(f[0]) for f in fields],
            "offsets": [f[1] for f in fields],
            "titles": [f[2] if len(f) == 3 else None for f in fields],
            "itemsize": dt.itemsize,
        }
        return np.dtype(spec, align=dt.isalignedstruct)
    return np.dtype((np.void, dt)) if dt.type is np.record else dt


def plain(a):
    """An array or scalar as a plain array."""
    a = np.asarray(a)
    dt = plain_dtype(a.dtype)
    if dt.names is not None:
        # This loses the alignment, as for records.
        dt = np.dtype((np.void, np.dtype((np.record, dt))))
    return a if dt is a.dtype else a.view(dt)


def describe(x, text=True):
    """What a call returned: class, elements and texts."""
    if isinstance(x, np.rec.recarray):
        out = {"kind": "recarray", "record": x.dtype.type is np.record, "data": plain(x)}
        if text:
            out |= {"str": str(x), "repr": repr(x)}
        return out
    if isinstance(x, np.record):
        return {"kind": "record", "data": plain(x), "str": str(x), "repr": repr(x)}
    if isinstance(x, (np.ndarray, np.generic)):
        return {"kind": "array", "record": x.dtype.type is np.record, "data": plain(x)}
    return {"kind": "array", "record": False, "data": np.array(x)}


def element(value, x, name):
    """Scalars lose the byte order of the array, and space at the end of texts."""
    dtype = x.dtype
    if dtype.names and isinstance(name, str) and dtype[name].char == "O" and not isinstance(value, np.ndarray):
        out = np.empty((), "O")
        out[()] = value
        return out
    if not isinstance(value, np.generic) or isinstance(value, np.void):
        return value
    if dtype.names:
        dtype = dtype[name]
    return np.array(value, dtype)


def step(x, op, *args):
    """One operation on a record array or a record. Those that change it return it."""
    if op == "attr":
        return element(getattr(x, args[0]), x, args[0])
    if op == "set_attr":
        setattr(x, *args)
        return x
    if op == "field":
        return x.field(*args)
    if op == "set_field":
        x.field(*args)
        return x
    if op == "get":
        return element(x[args[0]], x, args[0])
    if op == "set":
        x[args[0]] = args[1]
        return x
    if op == "view":
        return x.view(args[0])
    if op == "copy":
        return x.copy()
    if op == "reshape":
        return x.reshape(args[0])
    if op == "pprint":
        return x.pprint()
    raise ValueError(op)


def steps(a, todo):
    """`todo` done with `a.view(np.recarray)`."""
    x = a.view(np.recarray)
    for args in todo:
        x = step(x, *args)
    return x if isinstance(x, str) else describe(x)


# --- masked arrays ------------------------------------------------------------


def M(data, mask=None, fill=None, records=False):
    """The description of a masked array as an argument, see `build`."""
    return {"data": data, "mask": mask, "fill": fill, "records": records}


def build(v):
    """The object for an argument: descriptions become masked arrays, also in lists. `{"rec": a}` is
    `a.view(np.recarray)`, and `{"masked": None}` is the constant. Arrays are copied."""
    from numpy import ma

    if isinstance(v, dict):
        if "masked" in v:
            return ma.masked
        if "rec" in v:
            return v["rec"].copy("K").view(np.recarray)
        x = ma.MaskedArray(v["data"].copy("K"), mask=ma.nomask if v["mask"] is None else v["mask"])
        if v["fill"] is not None:
            x.fill_value = v["fill"]
        return x.view(ma.mrecords.MaskedRecords) if v["records"] else x
    if type(v) in (list, tuple):
        return type(v)(build(i) for i in v)
    return v.copy("K") if isinstance(v, np.ndarray) else v


def fill_value(x):
    x.fill_value  # noqa: B018  (makes the default one)
    return plain(x._fill_value).copy()


def describe_masked(x, raw=True):
    """What a function returned. Without `raw`, the data of masked elements do not count."""
    from numpy import ma

    if x is None:
        return None
    if x is ma.masked:
        return "masked"
    if isinstance(x, (str, int, float)) and not isinstance(x, np.generic):
        return x
    if not isinstance(x, ma.MaskedArray):
        out = describe(x, text=False)
        out["data"] = out["data"].copy()
        return out
    mask = None if x._mask is ma.nomask else plain(x._mask).copy()
    given = x._fill_value
    out = {
        "kind": "masked records" if isinstance(x, ma.mrecords.MaskedRecords) else "masked array",
        "record": x.dtype.type is np.record,
        "has fill value": given is not None,
        "filled": plain(ma.filled(x)).copy(),
        "mask": mask,
        "fill_value": fill_value(x),
    }
    # Looking at these must not change the array.
    x.__dict__["_fill_value"] = given
    if raw:
        out["data"] = plain(x._data).copy()
    return out
