"""The calls that the printing generators record. `crates/core/tests/printing/replay.rs` has the
same functions in Rust: options are dicts, and formatters are named, see `FORMATTERS`."""

import numpy as np
from numpy._core import arrayprint


def fail(x):
    raise ValueError(f"cannot print {x}")


FORMATTERS = {
    "angle": lambda x: f"<{x!s}>",
    "repr": lambda x: repr(x),
    "lines": lambda x: f"{x!s}\n--\n{x!s}{x!s}",
    "dots": lambda x: "...",
    "empty": lambda x: "",
    "return": lambda x: f"{x!s}\r\nb\x0bc\n",
    "wide": lambda x: "日本 " + str(x) + "\u3000",
    "fail": fail,
}


def options(d):
    d = dict(d)
    if d.get("formatter") is not None:
        d["formatter"] = {k: FORMATTERS[v] for k, v in d["formatter"].items()}
    return d


def scoped(f):
    """Run `f` with print options. Golden files know no records: `record` makes some."""

    def call(a, *args, scope=None, record=False, **opts):
        if record:
            a = a.view((np.record, a.dtype))
        args = (a, *args)
        if scope is None:
            return f(*args, **options(opts))
        with np.printoptions(**options(scope)):
            return f(*args, **options(opts))

    return call


@scoped
def array2string(a, **opts):
    return np.array2string(a, **opts)


@scoped
def array_repr(a, **opts):
    return np.array_repr(a, **opts)


@scoped
def array_str(a, **opts):
    return np.array_str(a, **opts)


@scoped
def scalars(a):
    """`str` and `repr` of all elements."""
    items = [a[i] for i in np.ndindex(a.shape)]
    return [str(x) for x in items], [repr(x) for x in items]


@scoped
def format_all(a, spec):
    return [format(a[i], spec) for i in np.ndindex(a.shape)]


@scoped
def format_array(a, spec):
    return format(a, spec)


@scoped
def dtype_text(d):
    return [
        str(d),
        repr(d),
        arrayprint.dtype_short_repr(d),
        arrayprint.dtype_is_implied(d),
    ]


@scoped
def to_text(a, d):
    return a.astype(d)


@scoped
def positional(a, **opts):
    return [np.format_float_positional(a[i], **opts) for i in np.ndindex(a.shape)]


@scoped
def scientific(a, **opts):
    return [np.format_float_scientific(a[i], **opts) for i in np.ndindex(a.shape)]


def get_options(*updates):
    """The options after some calls of set_printoptions, without the formatters."""
    with np.printoptions():
        for update in updates:
            np.set_printoptions(**options(update))
        d = np.get_printoptions()
        formatter = d.pop("formatter")
        assert d.pop("override_repr") is None
        d["formatter"] = None if formatter is None else sorted(formatter)
        d["threshold"] = float(d["threshold"])
        return d
