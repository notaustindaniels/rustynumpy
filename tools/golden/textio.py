"""Text files for the generators `gen_text_*.py`: sources, converters and results.

Import `golden` before this. A source is a pair `(kind, content)`:

* "str": a StringIO          * "bytes": a BytesIO
* "lines": a list            * "gen": a generator over a list
* "chunks": an object whose `read` returns the items of a list
* "path": a file with these bytes; "gz": the same, compressed

Converters are given by name (`CONVERTERS`); the tests in Rust have the same table. For
functions that take a dictionary, options are lists of pairs here.
"""

import gzip
import io
import os
import re
import tempfile
import warnings

import numpy as np
import numpy.ma as ma

_directory = tempfile.TemporaryDirectory()


def _fail(error):
    def convert(s):
        raise error

    return convert


def _raise_for_x(s):
    if "x" in _text(s):
        raise ValueError("there is an x")
    return 5


def _text(s):
    return s.decode("latin1") if isinstance(s, bytes) else s


CONVERTERS = {
    "int": int,
    "float": float,
    "complex": complex,
    "str": str,
    "bytes": bytes,
    "upper": lambda s: s.upper(),
    "len": len,
    "minus1": lambda s: -1,
    "half": lambda s: 0.5,
    "none": lambda s: None,
    "true": lambda s: True,
    "abc": lambda s: "abc",
    "bytes_abc": lambda s: b"abc",
    "empty": lambda s: "",
    "list": lambda s: [1, 2],
    "tuple": lambda s: (1, 2.5),
    "array": lambda s: np.array([1, 2]),
    "array0": lambda s: np.array(3),
    "hex": lambda s: int(s, 16),
    "or999": lambda s: int(s or -999),
    "skip1": lambda s: float(s[1:]),
    "percent": lambda s: float(_text(s).strip().rstrip("%")) / 100,
    "is_bytes": lambda s: type(s) is bytes,
    "value_error": _fail(ValueError("no value")),
    "type_error": _fail(TypeError("no type")),
    "key_error": _fail(KeyError("no key")),
    "no_x": _raise_for_x,
    "big": lambda s: 2**70,
}


class Chunks:
    def __init__(self, items):
        self.items = iter(items)

    def read(self, size):
        return next(self.items, "")


def open_source(source):
    kind, content = source
    if kind == "str":
        return io.StringIO(content)
    if kind == "bytes":
        return io.BytesIO(content)
    if kind == "lines":
        return list(content)
    if kind == "gen":
        return (line for line in content)
    if kind == "chunks":
        return Chunks(content)
    path = os.path.join(_directory.name, "data.txt" + (".gz" if kind == "gz" else ""))
    with open(path, "wb") as f:
        f.write(gzip.compress(content, mtime=0) if kind == "gz" else content)
    return path


def new_path(name):
    return os.path.join(_directory.name, name)


def our_names(message):
    """Long doubles are float64 in the port, where their dtype has that name too."""
    return message.replace("float128", "float64").replace("complex256", "complex128")


def call(fn):
    """Call `fn`, and issue its warnings without the addresses of files and the directory."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warnings.simplefilter("ignore", ResourceWarning)
        try:
            result, error = fn(), None
        except Exception as e:
            result, error = None, e
    for w in caught:
        message = str(w.message).replace(_directory.name + os.sep, "")
        message = re.sub(r"<_io.BytesIO object at 0x[0-9a-f]+>", "<_io.BufferedReader>", message)
        message = re.sub(r"<generator object .* at 0x[0-9a-f]+>", "<lines>", message)
        message = re.sub(r" at 0x[0-9a-f]+", "", message)
        warnings.warn(message, w.category, stacklevel=2)
    if error is not None:
        if isinstance(error, (TypeError, ValueError)) and len(error.args) == 1:
            error.args = (our_names(str(error)),)
        raise error
    return result


def converters(given):
    """A converter, or a dictionary of them, by their names."""
    if given is None or isinstance(given, str):
        return given and CONVERTERS[given]
    return {column: CONVERTERS[name] for column, name in given}


def loadtxt(source, **kwargs):
    if "converters" in kwargs:
        kwargs["converters"] = converters(kwargs["converters"])
    return call(lambda: np.loadtxt(open_source(source), **kwargs))


def reader(source, **kwargs):
    if "converters" in kwargs:
        kwargs["converters"] = converters(kwargs["converters"])
    read = np._core._multiarray_umath._load_from_filelike
    file = open_source(source)
    return call(lambda: read(iter(file) if isinstance(file, list) else file, **kwargs))


def masked_parts(a, usemask):
    """`(data, mask)` of a masked array, `(data, None)` of another one."""
    if isinstance(a, list):
        parts = [masked_parts(x, usemask) for x in a]
        return [d for d, _ in parts], [m for _, m in parts] if usemask else None
    if isinstance(a, ma.MaskedArray):
        return np.asarray(a.data), np.asarray(a.mask)
    if isinstance(a, ma.core.mvoid):
        raise TypeError("not expected")
    return a, None


def pairs(given):
    return dict(given) if isinstance(given, list) and given and type(given[0]) is tuple else given


def genfromtxt(source, **kwargs):
    if "converters" in kwargs:
        kwargs["converters"] = converters(kwargs["converters"])
    for name in ("missing_values", "filling_values"):
        if name in kwargs:
            kwargs[name] = pairs(kwargs[name])
    return masked_parts(call(lambda: np.genfromtxt(open_source(source), **kwargs)), kwargs.get("usemask"))


def savetxt(kind, x, **kwargs):
    """What `np.savetxt` writes: to a StringIO ("str"), a BytesIO or a file."""
    if kind == "str":
        out = io.StringIO(newline="")
        call(lambda: np.savetxt(out, x, **kwargs))
        return out.getvalue()
    if kind == "bytes":
        out = io.BytesIO()
        call(lambda: np.savetxt(out, x, **kwargs))
        return out.getvalue()
    path = new_path("out.txt" + (".gz" if kind == "gz" else ""))
    call(lambda: np.savetxt(path, x, **kwargs))
    with (gzip.open if kind == "gz" else open)(path, "rb") as f:
        return f.read()


def gives_objects(fn, *args, **kwargs):
    """Does the call return object arrays? The tests of these are apart."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            result = fn(*args, **kwargs)
        except Exception:
            return False
    parts = result if isinstance(result, (list, tuple)) else [result]
    parts = [x for part in parts for x in (part if isinstance(part, list) else [part])]
    return any(isinstance(x, np.ndarray) and x.dtype.hasobject for x in parts)
