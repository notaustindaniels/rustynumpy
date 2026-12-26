"""Helpers shared by the golden-file generators.

Import this module before numpy: it switches NumPy to its portable code paths, so
that the recorded results do not depend on the CPU of the machine that ran the
generator (NumPy uses less accurate SIMD versions of many functions when the CPU
has AVX2 or AVX-512).

Run a generator from anywhere with an interpreter that has numpy==2.5.3:

    python tools/golden/gen_<topic>.py            # write the golden file
    python tools/golden/gen_<topic>.py --check    # only compare with the existing one

Two levels:

* `Golden` records calls of array functions; `testkit::run_golden!` replays them.
* `write_records` and `raw` store plain records for kernels that know no arrays.

docs/TESTING.md has a complete example.
"""

import base64
import collections
import ctypes
import datetime
import gzip
import io
import json
import os
import pathlib
import re
import struct
import sys
import warnings
import zlib

os.environ.setdefault("NPY_DISABLE_CPU_FEATURES", "X86_V3 X86_V4 AVX512_ICL AVX512_SPR")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

if np.__version__ != "2.5.3":
    raise SystemExit(f"golden files must be generated with numpy 2.5.3, not {np.__version__}")

ROOT = pathlib.Path(__file__).resolve().parents[2]

WARN_SIZE = 500 * 1024
MAX_SIZE = 1024 * 1024
MAX_CASE_BYTES = 1024 * 1024

StringDType = np.dtypes.StringDType


# --- raw records: for kernels, which know nothing about arrays ----------------


def raw(values, dtype=None):
    """Encode numbers bit-exactly as "<code>:<base64 of the little-endian bytes>".

    `code` is a NumPy type string without byte order (f8, i4, c16, b1, ...).
    Read it in Rust with `testkit::raw::vec::<f64>(&record["x"])`.
    """
    a = np.ascontiguousarray(values, dtype=dtype).ravel()
    a = a.astype(a.dtype.newbyteorder("<"), copy=False)
    return f"{a.dtype.kind}{a.dtype.itemsize}:{_b64(a.tobytes())}"


def raw_bytes(data):
    """Encode a bytes object; read it with `testkit::raw::bytes`."""
    return "b:" + _b64(data)


def path(crate, topic):
    """Path of the golden file `topic` of `crates/<crate>`."""
    return ROOT / "crates" / crate / "tests" / "golden" / f"{topic}.jsonl.gz"


def write_records(crate, topic, records):
    """Write JSON-serialisable dicts, one per line. The output is reproducible."""
    _write(crate, topic, [_dumps(record) for record in records])


def _write(crate, topic, lines):
    target = path(crate, topic)
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", compresslevel=9, mtime=0, filename="") as f:
        for line in lines:
            f.write(line.encode() + b"\n")
    data = buffer.getvalue()
    name = target.relative_to(ROOT)
    if len(data) > MAX_SIZE:
        raise SystemExit(f"{name}: {len(data) / 1024:.0f} KiB is over the limit of 1 MiB")
    if "--check" in sys.argv[1:]:
        # Compare the text: another zlib may compress the same text differently.
        text = gzip.decompress(target.read_bytes()).decode() if target.exists() else ""
        old = text.splitlines()
        if old != lines:
            first = next((i for i, (a, b) in enumerate(zip(old, lines)) if a != b), None)
            where = f"{len(old)} records, now {len(lines)}" if first is None else f"record {first}"
            raise SystemExit(f"{name} differs from what this generator produces: {where}")
        print(f"{name}: up to date, {len(lines)} records")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    print(f"{name}: {len(lines)} records, {len(data) / 1024:.0f} KiB")
    if len(data) > WARN_SIZE:
        print("  warning: aim for less than 500 KiB")


def _dumps(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False)


def _b64(data):
    return base64.b64encode(bytes(data)).decode()


# --- encoding of values -------------------------------------------------------
#
# JSON null, booleans, integers, strings and lists stand for themselves. All
# other values are objects with one distinguishing key:
#
#   {"i": "123..."}            int outside of -2**63 .. 2**64-1
#   {"f": "<16 hex digits>"}   float, as its bits
#   {"c": [re, im]}            complex, two of the above
#   {"u": [..]}                str that is not valid Unicode, as code points
#   {"b": base64}              bytes
#   {"t": [..]}                tuple; with "name" and "fields": namedtuple
#   {"m": [[k, v], ..]}        dict
#   {"s": [start, stop, step]} slice
#   {"k": "ellipsis"|"novalue"}
#   {"dtype": D}               dtype instance
#   {"type": name}             scalar type or DType class; "char": its dtype
#   {"ufunc": name}
#   {"date": [..]}, {"datetime": [..]}, {"timedelta": [..]}
#   {"a": {..}}                array or NumPy scalar
#   {"o": value, "r": repr}    plain result that may be an element of an object
#                              array; "o" is missing if only the repr can be stored
#
# An array argument is {"d": D, "sh": shape, "st": strides unless C order, "ro": true if
# read-only, "buf": number of its memory block, "off": offset in it, "own": true if it is
# the owner of the block}. Scalars and results carry their elements instead of "buf": "x",
# base64 of the bytes in C order; "objs" for objects; "strs" for StringDType with null for
# missing ones. Results have "in": [block, offset] if they are views of an argument.
#
# A memory block in "bufs" is {"x": bytes, "mis": address modulo 16, "own": [dtype, shape,
# strides] of the owner if it is an argument}. Blocks that hold references are given as
# "d", "n" (count) and "objs" or "strs", with "x" only if other bytes than those are nonzero.
# "after" holds the blocks that the call changed, objects as their repr.
#
# D is "d", ">d", "S5", "M[25s]" (dtype.char, a size where the type needs one,
# and ">" for byte-swapped data) or an object for the parametric dtypes.


class Unencodable(TypeError):
    """The value cannot be stored in a golden file."""


def encode_dtype(dt):
    """JSON form of a dtype."""
    if dt.metadata is not None:
        raise Unencodable("dtype metadata cannot be recorded; use dtypes without metadata")
    if isinstance(dt, StringDType):
        out = {"coerce": dt.coerce}
        if hasattr(dt, "na_object"):
            out["na"] = encode_value(dt.na_object)
        return {"vstring": out}
    if type(dt) is not type(np.dtype(dt.char)) and dt.kind != "V" or dt.char == "c":
        raise Unencodable(f"cannot record dtype {dt!r}")
    if dt.type is np.record:
        raise Unencodable("np.record dtypes are not supported; use a plain structured dtype")
    if dt.kind == "V" and dt.type is not np.void or dt.kind != "V" and dt.names is not None:
        raise Unencodable(f"cannot record dtype {dt!r}: its scalar type is not np.void")
    if dt.subdtype is not None:
        base, shape = dt.subdtype
        return {"base": encode_dtype(base), "shape": list(shape)}
    if dt.names is not None:
        fields = []
        for name in dt.names:
            field, offset, *title = dt.fields[name]
            title = title[0] if title else None
            if not isinstance(title, (str, type(None))):
                raise Unencodable("field titles must be strings")
            fields.append([encode_value(name), encode_value(title), encode_dtype(field), offset])
        return {
            "fields": fields,
            "size": dt.itemsize,
            "align": dt.alignment,
            "aligned": dt.isalignedstruct,
        }
    order = ">" if dt.byteorder == ">" else ""
    if dt.char in "Mm":
        unit, num = np.datetime_data(dt)
        num = "" if num == 1 else num
        return f"{order}{dt.char}[{num}{unit}]"
    if dt.char in "SV":
        return f"{dt.char}{dt.itemsize}"
    if dt.char == "U":
        return f"{order}U{dt.itemsize // 4}"
    return order + dt.char


def _encode_float(x):
    return {"f": struct.pack(">d", x).hex()}


# Types with a meaning as a dtype argument.
_PYTHON_TYPES = {bool: "?", int: "l", float: "d", complex: "D", str: "U", bytes: "S", object: "O"}


def _encode_type(t):
    if t in _PYTHON_TYPES:
        return {"type": t.__name__, "char": _PYTHON_TYPES[t]}
    if issubclass(t, np.generic) and t.__module__ == "numpy":
        out = {"type": f"np.{t.__name__}"}
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                out["char"] = np.dtype(t).char
        except (TypeError, DeprecationWarning):
            pass  # abstract types such as np.floating
        return out
    if issubclass(t, np.dtype):
        out = {"type": f"np.dtypes.{t.__name__}"}
        try:
            out["char"] = t().char
        except TypeError:
            pass  # abstract, or it needs parameters
        return out
    raise Unencodable(f"cannot record the type {t!r}")


def encode_value(v, encode_array=None):
    """JSON form of any value but arrays, which `encode_array` takes care of."""
    if v is None or v is True or v is False:
        return v
    if v is Ellipsis:
        return {"k": "ellipsis"}
    if v is np._NoValue:
        return {"k": "novalue"}
    if isinstance(v, (np.ndarray, np.generic)):
        if encode_array is None:
            raise Unencodable("arrays and NumPy scalars cannot be nested here")
        return {"a": encode_array(v)}
    if isinstance(v, np.dtype):
        return {"dtype": encode_dtype(v)}
    if isinstance(v, np.ufunc):
        return {"ufunc": v.__name__}
    if isinstance(v, type):
        return _encode_type(v)
    kind = type(v)
    if kind is int:
        return v if -(2**63) <= v < 2**64 else {"i": str(v)}
    if kind is float:
        return _encode_float(v)
    if kind is complex:
        return {"c": [_encode_float(v.real)["f"], _encode_float(v.imag)["f"]]}
    if kind is str:
        try:
            v.encode()
            return v
        except UnicodeEncodeError:
            return {"u": [ord(c) for c in v]}
    if kind in (bytes, bytearray):
        return {"b": _b64(v)}

    def rec(x):
        return encode_value(x, encode_array)

    if kind is list:
        return [rec(x) for x in v]
    if isinstance(v, tuple):
        out = {"t": [rec(x) for x in v]}
        if hasattr(v, "_fields"):
            out.update(name=kind.__name__, fields=list(v._fields))
        elif kind is not tuple:
            raise Unencodable(f"cannot record a {kind.__name__}")
        return out
    if kind is dict:
        return {"m": [[rec(k), rec(x)] for k, x in v.items()]}
    if kind is slice:
        return {"s": [rec(v.start), rec(v.stop), rec(v.step)]}
    if kind is datetime.datetime and v.tzinfo is None:
        return {"datetime": [v.year, v.month, v.day, v.hour, v.minute, v.second, v.microsecond]}
    if kind is datetime.date:
        return {"date": [v.year, v.month, v.day]}
    if kind is datetime.timedelta:
        return {"timedelta": [v.days, v.seconds, v.microseconds]}
    raise Unencodable(
        f"cannot record a value of type {kind.__module__}.{kind.__qualname__}; pass or return "
        "arrays, scalars, strings, dtypes and tuples, lists or dicts of them (wrap the function "
        "in a lambda if needed)"
    )


def _repr(v):
    text = repr(v)
    if re.search(r" at 0x[0-9a-f]+", text):
        raise Unencodable(f"the repr of an object contains its address: {text}")
    return encode_value(text)


# --- memory -------------------------------------------------------------------


def _address(a):
    return a.__array_interface__["data"][0]


def _extent(a):
    """First and last+1 address of the elements of `a`."""
    lo = hi = _address(a)
    if a.size:
        for n, s in zip(a.shape, a.strides):
            lo, hi = lo + min(0, (n - 1) * s), hi + max(0, (n - 1) * s)
        hi += a.dtype.itemsize
    return lo, hi


def _root(a):
    """The array that `a` is (indirectly) a view of."""
    b = a
    while b is not None:
        if isinstance(b, np.ndarray):
            a = b
        elif not hasattr(b, "base"):
            break
        b = b.base
    return a


def _slots(dt, offset=0):
    """Offsets of the object pointers in one element of `dt`."""
    if dt.char == "O":
        return [offset]
    if dt.subdtype is not None:
        base, shape = dt.subdtype
        n = int(np.prod(shape, dtype=int))
        return [s for i in range(n) for s in _slots(base, offset + i * base.itemsize)]
    if dt.names is not None and dt.hasobject:
        return [
            s for name in dt.names for s in _slots(dt.fields[name][0], offset + dt.fields[name][1])
        ]
    return []


def _padding(dt):
    """Boolean mask over the bytes of one element: True where no field lives."""
    mask = np.ones(dt.itemsize, bool)
    if dt.subdtype is not None:
        base, shape = dt.subdtype
        return np.tile(_padding(base), int(np.prod(shape, dtype=int)))
    if dt.names is None:
        return ~mask
    for name in dt.names:
        field, offset = dt.fields[name][:2]
        mask[offset : offset + field.itemsize] &= _padding(field)
    return mask


def _object_at(address):
    try:
        return ctypes.py_object.from_address(address).value
    except ValueError:  # NULL, which NumPy reads as None
        return None


def _writeable(a):
    """`a.flags.writeable`, which warns for results of `np.broadcast_arrays`."""
    return bool(a.flags.num & 0x400)


def _is_longdouble(dt):
    return dt.char in "gG"


def _has_longdouble(dt):
    if dt.subdtype is not None:
        return _has_longdouble(dt.subdtype[0])
    if dt.names is not None:
        return any(_has_longdouble(dt.fields[n][0]) for n in dt.names)
    return _is_longdouble(dt)


def _narrow(data, dt):
    """Bytes of numbers of the longdouble type `dt` as float64 numbers, if that is lossless."""
    wide = np.frombuffer(data, np.dtype("g").newbyteorder(dt.byteorder)).astype("g")
    with np.errstate(all="ignore"):
        narrow = wide.astype(np.float64)
    if not np.array_equal(narrow.astype(np.longdouble), wide, equal_nan=True):
        raise Unencodable(
            "a longdouble value does not fit in a float64, which is what longdouble is in the port"
        )
    return narrow.astype(np.dtype("d").newbyteorder(dt.byteorder)).tobytes()


class _Memory:
    """The memory blocks behind the array arguments of one call."""

    def __init__(self):
        self.blocks = []  # [lo, hi, root, all roots]

    def add(self, a):
        root = _root(a)
        lo, hi = _extent(root)
        alo, ahi = _extent(a)
        if a.size and not lo <= alo <= ahi <= hi:
            root, lo, hi = a, alo, ahi
        block = [lo, hi, root, [root]]
        others = []
        for b in self.blocks:
            # Empty blocks never overlap anything, but may be shared as such.
            same = any(r is root for r in b[3]) or (b[0] < block[1] and block[0] < b[1])
            if not same:
                others.append(b)
            else:
                if b[2] is not block[2] and (b[2].dtype.hasobject or root.dtype.hasobject):
                    raise Unencodable("overlapping object arrays must be views of one array")
                keep = b[2] if b[1] - b[0] >= block[1] - block[0] else block[2]
                block = [min(b[0], block[0]), max(b[1], block[1]), keep, b[3] + block[3]]
        self.blocks = others + [block]

    def freeze(self, arrays):
        self.blocks.sort(key=lambda b: next(i for i, a in enumerate(arrays) if self.owns(b, a)))
        total = sum(b[1] - b[0] for b in self.blocks)
        if total > MAX_CASE_BYTES:
            raise Unencodable(f"the arguments refer to {total} bytes of memory; copy small views")
        self.refs = any(b[2].dtype.hasobject for b in self.blocks)
        self.owners = [
            next(
                (a for a in arrays if a is root and a.flags.owndata and _extent(a) == (lo, hi)),
                None,
            )
            for lo, hi, root, _ in self.blocks
        ]
        self.padded = []  # (root, which of its bytes are padding)
        for i, (lo, hi, root, _) in enumerate(self.blocks):
            if (
                root.size
                and root.dtype.names is not None
                and root.flags.owndata
                and (root.flags.c_contiguous or root.flags.f_contiguous)
                and _extent(root) == (lo, hi)
                and (element := _padding(root.dtype)).any()
            ):
                padding = np.tile(element, root.size)
                for a in arrays:
                    if a.nbytes and (place := self.find(a))[0] == i:
                        # The call can see these bytes through a view with another dtype.
                        shape, strides = (*a.shape, a.itemsize), (*a.strides, 1)
                        seen = np.ndarray(shape, bool, padding.data, place[1], strides)
                        seen[..., ~_padding(a.dtype)] = False
                self.padded.append((root, padding))

    def fill_padding(self):
        """Give the padding of structured arrays known contents.

        NumPy leaves it uninitialised, so it would differ from run to run. The bytes
        vary from element to element to expose a port that compares them.
        """
        for root, padding in self.padded:
            lo, hi = _extent(root)
            data = np.frombuffer((ctypes.c_char * (hi - lo)).from_address(lo), np.uint8)
            pattern = (np.arange(hi - lo) * 37 + GAP).astype(np.uint8)
            data[padding] = pattern[padding]

    @staticmethod
    def owns(block, a):
        lo, hi, _, roots = block
        p, q = _extent(a)
        return any(r is _root(a) for r in roots) or (p < q and lo <= p and q <= hi)

    def find(self, a):
        """Number of the block that holds `a`, and the offset in it."""
        for i, b in enumerate(self.blocks):
            if self.owns(b, a):
                return i, _address(a) - b[0]
        return None

    def encode(self, final=False):
        """Contents of all blocks. After the call, objects are recorded as their repr."""
        return [self._encode_block(i, final) for i in range(len(self.blocks))]

    def _encode_block(self, i, final):
        lo, hi, root, _ = self.blocks[i]
        dt = root.dtype
        out = {}
        if isinstance(dt, StringDType) or dt.hasobject:
            if not (root.flags.c_contiguous or root.flags.f_contiguous):
                raise Unencodable("object arrays must be views of a contiguous array")
            if hi - lo != root.nbytes:
                raise Unencodable("overlapping object arrays must be views of one array")
            out["d"] = encode_dtype(dt)
            out["n"] = root.size
        if isinstance(dt, StringDType):
            out["strs"] = [_encode_string(dt, s) for s in root.ravel("K")]
        elif dt.hasobject:
            encode = _repr if final else _encode_object
            data = bytearray(ctypes.string_at(lo, hi - lo))
            objs = []
            slots = _slots(dt)
            for start in range(0, hi - lo, dt.itemsize or 1):
                for s in slots:
                    objs.append(encode(_object_at(lo + start + s)))
                    data[start + s : start + s + 8] = bytes(8)
            out["objs"] = objs
            if any(data):
                out["x"] = _b64(data)
        else:
            data = ctypes.string_at(lo, hi - lo)
            if _has_longdouble(dt):
                if not _is_longdouble(dt):
                    raise Unencodable("structured dtypes with longdouble fields are not supported")
                data = _narrow(data, dt)
            out["x"] = _b64(data)
            if lo % 16:
                out["mis"] = lo % 16
        owner = self.owners[i]
        if owner is not None and not final:
            out["own"] = [encode_dtype(owner.dtype), list(owner.shape), _strides(owner)]
        return out


def _strides(a):
    return [s // 2 for s in a.strides] if _is_longdouble(a.dtype) else list(a.strides)


def _encode_string(dt, s):
    if hasattr(dt, "na_object") and (s is dt.na_object or not isinstance(s, str)):
        return None
    return encode_value(s)


def _c_strides(shape, itemsize):
    out = []
    for n in reversed(shape):
        out.append(itemsize)
        itemsize *= n
    return out[::-1] if itemsize else [0] * len(shape)


def _plain_array(a):
    if type(a) is not np.ndarray:
        raise Unencodable(
            f"cannot record a {type(a).__name__}; pass or return plain arrays (np.asarray)"
        )


def _layout(a, out):
    itemsize = a.dtype.itemsize // 2 if _is_longdouble(a.dtype) else a.dtype.itemsize
    strides = _strides(a)
    if strides != _c_strides(a.shape, itemsize):
        out["st"] = strides
    if not _writeable(a):
        out["ro"] = True


def _encode_object(v):
    """An element of an object array. Arrays in it share no memory with others."""

    def encode_array(a):
        if isinstance(a, np.generic):
            return _encode_generic(a)
        _plain_array(a)
        return _encode_elements(a, {"d": encode_dtype(a.dtype), "sh": list(a.shape)}, final=False)

    return encode_value(v, encode_array)


def _encode_generic(x, final=False):
    """A NumPy scalar. (np.asarray would change the dtype of empty strings.)"""
    dt = x.dtype
    out = {"d": encode_dtype(dt), "sh": [], "scalar": True}
    if dt.hasobject:
        return _encode_elements(np.asarray(x), out, final)
    data = x.tobytes()[: dt.itemsize]  # an empty string gives one NUL
    if _is_longdouble(dt):
        data = _narrow(data, dt)
    elif _has_longdouble(dt):
        raise Unencodable("structured dtypes with longdouble fields are not supported")
    out["x"] = _b64(_clean(data, dt))
    return out


def _clean(data, dt):
    """Zero the padding between fields of a result: it is not initialised."""
    if dt.names is None or not data:
        return data
    data = np.frombuffer(bytearray(data), np.uint8).reshape(-1, dt.itemsize)
    data[:, _padding(dt)] = 0
    return data.tobytes()


def _encode_elements(a, out, final):
    """Elements in C order: "strs", or "x" and for objects "objs"."""
    dt = a.dtype
    if a.nbytes > MAX_CASE_BYTES:
        raise Unencodable(f"a result of {a.nbytes} bytes is too large to record")
    if isinstance(dt, StringDType):
        out["strs"] = [_encode_string(dt, s) for s in a.ravel()]
    elif dt.hasobject:
        encode = _repr if final else _encode_object
        data = bytearray(a.size * dt.itemsize)
        objs = []
        slots = _slots(dt)
        start = 0
        for index in np.ndindex(a.shape):
            p = _address(a) + sum(i * s for i, s in zip(index, a.strides))
            data[start : start + dt.itemsize] = ctypes.string_at(p, dt.itemsize)
            for s in slots:
                objs.append(encode(_object_at(p + s)))
                data[start + s : start + s + 8] = bytes(8)
            start += dt.itemsize
        out["objs"] = objs
        if len(slots) * 8 != dt.itemsize:
            out["x"] = _b64(_clean(data, dt))
    else:
        data = a.tobytes()
        if _is_longdouble(dt):
            data = _narrow(data, dt)
        elif _has_longdouble(dt):
            raise Unencodable("structured dtypes with longdouble fields are not supported")
        out["x"] = _b64(_clean(data, dt))
    return out


# --- recording calls ----------------------------------------------------------

# Exceptions the port can raise (`ErrorKind`). Anything else is a mistake in the
# generator.
_EXCEPTIONS = set(
    """ValueError TypeError IndexError KeyError AttributeError NameError AxisError
    ZeroDivisionError OverflowError FloatingPointError _ArrayMemoryError MemoryError
    NotImplementedError RuntimeError RecursionError BufferError OSError FileNotFoundError EOFError
    LookupError SyntaxError SystemError StopIteration UnicodeError UnicodeEncodeError
    UnicodeDecodeError AssertionError BadZipFile UnpicklingError TokenError LinAlgError MaskError
    MAError PolyDomainError ConverterError ConverterLockError TooHardError DTypePromotionError _UFuncNoLoopError
    _UFuncBinaryResolutionError _UFuncInputCastingError
    _UFuncOutputCastingError""".split()
)


def _exception_name(e):
    """Name of the class of a recordable exception, else None."""
    # `__name__` of NumPy's private exceptions is the one of their public base class.
    name = type(e).__qualname__
    if isinstance(e, NameError):
        # From np.bmat, or from a typing mistake in the generator?
        tb = e.__traceback__
        while tb.tb_next is not None:
            tb = tb.tb_next
        if not tb.tb_frame.f_globals.get("__name__", "").startswith("numpy"):
            return None
    return name if name in _EXCEPTIONS else None


class Golden:
    """Records calls of real NumPy functions for `run_golden!` to replay.

    `crate` is the directory below crates/ whose tests will read the file.
    `rng` is a generator seeded from the topic. A case that repeats an earlier
    one is an error, or skipped (and counted) with `duplicates="skip"`.
    """

    def __init__(self, crate, topic, duplicates="error"):
        if duplicates not in ("error", "skip"):
            raise ValueError("duplicates must be 'error' or 'skip'")
        self.crate = crate
        self.topic = topic
        self.duplicates = duplicates
        self.rng = np.random.default_rng(zlib.crc32(topic.encode()))
        self.lines = []
        self.seen = {}
        self.stats = {}

    def case(self, op, fn, /, *args, mutates=(), **kwargs):
        """Call `fn(*args, **kwargs)` and record arguments and outcome as `op`.

        Exceptions and warnings are part of the outcome. `mutates` names the
        arguments (positions and keywords) that the call may write to; writing
        to any other argument is an error in the generator. Returns the result
        of the call, or None if it raised.
        """
        if isinstance(mutates, (int, str)):
            mutates = (mutates,)
        named = dict(enumerate(args)) | kwargs
        for m in mutates:
            if m not in named:
                raise ValueError(f"mutates names {m!r}, which is not an argument of {op}")

        # Array arguments are found first, so that shared memory is known.
        arrays = []

        def collect(a):
            if isinstance(a, np.ndarray):
                _plain_array(a)
                arrays.append(a)
            return None

        for v in named.values():
            encode_value(v, collect)
        memory = _Memory()
        for a in arrays:
            memory.add(a)
        memory.freeze(arrays)
        memory.fill_padding()

        def encode_arg(a):
            if isinstance(a, np.generic):
                return _encode_generic(a)
            block, offset = memory.find(a)
            root = memory.blocks[block][2]
            if (_is_longdouble(a.dtype) or _is_longdouble(root.dtype)) and (
                a.dtype.byteorder != root.dtype.byteorder
                or _is_longdouble(a.dtype) != _is_longdouble(root.dtype)
            ):
                raise Unencodable("cannot mix longdouble and other views of one memory block")
            if _is_longdouble(a.dtype):
                if offset % 16 or any(s % 16 for s in a.strides):
                    raise Unencodable("longdouble arrays must be aligned")
                offset //= 2
            out = {"d": encode_dtype(a.dtype), "sh": list(a.shape), "buf": block}
            if offset:
                out["off"] = offset
            _layout(a, out)
            if a is memory.owners[block]:
                out["own"] = True
            return out

        record = {"op": op, "args": [encode_value(v, encode_arg) for v in args]}
        if kwargs:
            record["kw"] = {k: encode_value(v, encode_arg) for k, v in kwargs.items()}
        if arrays:
            record["bufs"] = memory.encode()

        key = _dumps(record)
        if key in self.seen:
            if self.duplicates == "error":
                raise ValueError(
                    f"this case of {op!r} is identical to case {self.seen[key]} "
                    "(use Golden(..., duplicates='skip') if that is expected)"
                )
            self._count(op)["duplicates"] += 1
            return None

        before = memory.encode(final=True)
        layouts = [(a.shape, a.strides, a.dtype, _writeable(a)) for a in arrays]
        result = None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            # About files that the garbage collector has to close.
            warnings.simplefilter("ignore", ResourceWarning)
            try:
                result = fn(*args, **kwargs)
            except Exception as e:
                name = _exception_name(e)
                if name is None:
                    raise
                record["err"] = [name, encode_value(str(e))]
        if "err" not in record:
            record["ok"] = self._encode_result(result, memory)
        if caught:
            record["warn"] = [[w.category.__name__, encode_value(str(w.message))] for w in caught]

        if layouts != [(a.shape, a.strides, a.dtype, _writeable(a)) for a in arrays]:
            raise Unencodable(
                f"{op} changed the shape, strides, dtype or flags of an argument; wrap it in a "
                "function that works on a copy and returns it"
            )
        memory.fill_padding()
        after = memory.encode(final=True)
        allowed = set()
        for m in mutates:
            encode_value(
                named[m],
                lambda a: allowed.add(memory.find(a)[0]) if isinstance(a, np.ndarray) else None,
            )
        changed = {str(i): new for i, (old, new) in enumerate(zip(before, after)) if old != new}
        for i in changed:
            if int(i) not in allowed:
                names = [
                    repr(k)
                    for k, v in named.items()
                    if isinstance(v, np.ndarray) and memory.find(v)[0] == int(i)
                ]
                raise ValueError(
                    f"{op} modified argument {' and '.join(names) or '(nested array)'}, "
                    "which is not listed in mutates="
                )
        if changed:
            for block in changed.values():
                for k in ("d", "n", "mis"):
                    block.pop(k, None)
            record["after"] = changed

        self.seen[key] = len(self.lines)
        self.lines.append(_dumps(record))
        stats = self._count(op)
        stats["cases"] += 1
        stats["bytes"] += len(self.lines[-1])
        stats["warnings"] += bool(caught)
        if "err" in record:
            stats[record["err"][0]] += 1
        return result

    def _encode_result(self, result, memory):
        def encode_array(a):
            if isinstance(a, np.generic):
                return _encode_generic(a, final=True)
            _plain_array(a)
            out = {"d": encode_dtype(a.dtype), "sh": list(a.shape)}
            _layout(a, out)
            if a.nbytes and (place := memory.find(a)):
                block, offset = place
                out["in"] = [block, offset // 2 if _is_longdouble(a.dtype) else offset]
            return _encode_elements(a, out, final=True)

        def plain(v):
            # An element of an object array comes back as a Python object, for
            # which the port returns a 0-d object array: compared by repr.
            if type(v) in (tuple, list) and v is result:
                items = [plain(x) for x in v]
                items = items if type(v) is list else {"t": items}
                if memory.refs:
                    try:
                        encode_value(v)  # refuses arrays, which an object repr should not hold
                        return {"o": items, "r": _repr(v)}
                    except Unencodable:
                        pass
                return items
            if isinstance(v, (np.ndarray, np.generic)):
                return encode_value(v, encode_array)
            if not memory.refs:
                out = encode_value(v, encode_array)
                return {"o": out, "r": _repr(v)} if type(v) in (float, complex, str, bytes) else out
            out = {"r": _repr(v)}
            try:
                out["o"] = encode_value(v, encode_array)
            except Unencodable:
                pass  # the repr is enough
            return out

        return plain(result)

    def _count(self, op):
        return self.stats.setdefault(op, collections.Counter())

    def save(self):
        """Write the golden file and print how the cases are distributed."""
        if not self.lines:
            raise ValueError("no cases were recorded")
        total = sum(s["bytes"] for s in self.stats.values())
        width = max(len(op) for op in self.stats)
        for op, s in sorted(self.stats.items(), key=lambda x: -x[1]["bytes"]):
            line = (
                f"  {op:{width}} {s['cases']:6} cases {100 * s['bytes'] / total:5.1f}% of the data"
            )
            for name, n in s.items():
                if name not in ("cases", "bytes") and n:
                    line += f", {n} {name}"
            print(line)
        _write(self.crate, self.topic, self.lines)


# --- inputs -------------------------------------------------------------------

BOOL = [np.dtype("?")]
SIGNED = [np.dtype(c) for c in "bhil"]
UNSIGNED = [np.dtype(c) for c in "BHIL"]
INTEGERS = SIGNED + UNSIGNED
FLOATS = [np.dtype(c) for c in "efd"]
COMPLEX = [np.dtype(c) for c in "FD"]
# One dtype per numeric representation.
ALL_NUMERIC = BOOL + INTEGERS + FLOATS + COMPLEX
# Second type numbers for 64-bit integers: `longlong` and `ulonglong`.
LONGLONGS = [np.dtype(c) for c in "qQ"]
# In the port these are float64 and complex128. They can be recorded as long as all
# values fit in a float64, so they are not part of the lists below.
LONGDOUBLES = [np.dtype(c) for c in "gG"]
DATETIMES = [np.dtype(c) for c in ("M8[D]", "M8[ns]", "M8[25s]", "M8")]
TIMEDELTAS = [np.dtype(c) for c in ("m8[D]", "m8[ms]", "m8[7h]", "m8")]
STRINGS = [np.dtype("S5"), np.dtype("U3")]
STRUCTURED = [
    np.dtype([("a", "i4"), ("b", "f8")]),
    np.dtype([("x", ">i2", (2,)), ("n", [("s", "S3"), ("c", "c8")])], align=True),
]
VSTRINGS = [StringDType(), StringDType(na_object=np.nan)]
ALL_DTYPES = (
    ALL_NUMERIC
    + LONGLONGS
    + DATETIMES
    + TIMEDELTAS
    + STRINGS
    + [np.dtype("V6")]
    + STRUCTURED
    + [np.dtype("O")]
    + VSTRINGS
)

# Memory between the elements of strided inputs, to make stray accesses visible.
GAP = 0xA5


def _filled(shape, dtype):
    a = np.zeros(shape, dtype)
    if _is_longdouble(dtype):
        a[...] = GAP
    elif not (dtype.hasobject or isinstance(dtype, StringDType)):
        a.reshape(-1).view(np.uint8)[...] = GAP
    return a


def _strided(a):
    if a.ndim == 0:
        out = _filled(3, a.dtype)[1:2].reshape(())
    else:
        root = _filled([2 * n + 1 for n in a.shape], a.dtype)
        out = root[tuple(slice(1, None, 2) for _ in a.shape)]
    out[...] = a
    return out


def _reversed(a):
    if a.ndim == 0:
        return None
    flip = (slice(None, None, -1),) * a.ndim
    return a[flip].copy()[flip]


def _transposed(a):
    if a.ndim < 2:
        return None
    axes = [*range(1, a.ndim), 0]
    return a.transpose(axes).copy("C").transpose(np.argsort(axes))


def _unaligned(a):
    unmovable = a.dtype.hasobject or isinstance(a.dtype, StringDType) or _has_longdouble(a.dtype)
    if a.dtype.alignment == 1 or a.size == 0 or unmovable:
        return None
    raw = np.full(a.nbytes + 1, GAP, np.uint8)
    out = np.ndarray(a.shape, a.dtype, buffer=raw, offset=1)
    out[...] = a
    return out


def _byteswapped(a):
    if isinstance(a.dtype, StringDType) or a.dtype.newbyteorder("S") == a.dtype:
        return None
    return a.astype(a.dtype.newbyteorder("S"))


def _broadcast(a):
    if a.ndim == 0 or a.shape[0] < 2:
        return None
    out = np.broadcast_to(a[:1].copy(), a.shape)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out.flags.writeable = True
    return out


def _readonly(a):
    out = a.copy("C")
    out.flags.writeable = False
    return out


LAYOUTS = {
    "C": lambda a: a.copy("C"),
    "F": lambda a: a.copy("F"),
    "strided": _strided,
    "reversed": _reversed,
    "transposed": _transposed,
    "unaligned": _unaligned,
    "byteswapped": _byteswapped,
    "broadcast": _broadcast,
    "readonly": _readonly,
}


def layouts(a, only=None, skip=()):
    """Yield `a` in every memory layout, each in memory of its own.

    See `LAYOUTS` for the names `only` and `skip` accept. Layouts that make no
    difference for `a` are left out. "broadcast" repeats the first entry of the
    first axis (stride 0), so it is the only one with other values than `a`.
    """
    a = np.asarray(a)
    unknown = {*(only or ()), *skip} - LAYOUTS.keys()
    if unknown:
        raise ValueError(f"unknown layouts {unknown}")
    seen = set()
    for name, make in LAYOUTS.items():
        if name in skip or (only is not None and name not in only):
            continue
        out = make(a)
        if out is None:
            continue
        signature = (
            out.strides,
            _address(out) - _extent(_root(out))[0],
            (str(out.dtype), out.dtype.str),
            out.flags.writeable,
        )
        if signature not in seen:
            seen.add(signature)
            yield out


def special(dtype):
    """One-dimensional array of values worth testing for `dtype`."""
    dtype = np.dtype(dtype)
    kind = dtype.kind
    if isinstance(dtype, StringDType):
        # Stored inline up to 15 bytes, with a short header up to 255, else long.
        values = ["", "a", "abc", "\u00e9\u4e2d\U0001f600", " x ", "a\0b", "f" * 15, "g" * 16]
        values += ["h" * 255, "i" * 256]
        if hasattr(dtype, "na_object"):
            values.insert(3, dtype.na_object)
        return np.array(values, dtype)
    if kind == "b":
        return np.array([False, True])
    if kind in "iu":
        info = np.iinfo(dtype)
        values = [0, 1, 2, 3, 7, 10, 100, info.max // 2, info.max - 1, info.max]
        values += [info.max // 2 + 1] if kind == "u" else [-1, -2, -7, info.min, info.min + 1]
        return np.array(values, dtype)
    if kind == "f":
        info = np.finfo(dtype)
        one = dtype.type(1)
        values = [0.0, 1.0, 0.5, 1.5, 2.0, 2.5, 3.0, 10.0, 0.1]
        values += [np.inf, info.max, info.tiny, info.smallest_subnormal]
        values += [np.nextafter(one, dtype.type(2)), np.nextafter(one, dtype.type(0))]
        values = np.array(values, dtype.newbyteorder("="))
        return np.concatenate([values, -values, [dtype.type(np.nan)]]).astype(dtype)
    if kind == "c":
        info = np.finfo(dtype)
        part = [0.0, -0.0, 1.0, -2.5, np.inf, -np.inf, np.nan]
        big, small = float(info.max), float(info.smallest_subnormal)
        values = [complex(x, y) for x in part for y in part]
        values += [complex(big, big), complex(-big, small), complex(small, -small)]
        return np.array(values, dtype)
    if kind in "mM":
        limit = 2**63 - 1
        ticks = [0, 1, -1, 2, 365, -(10**6), limit, -limit, -(2**63)]
        return np.array(ticks, "i8").view(dtype.newbyteorder("=")).astype(dtype)
    if kind in "SU":
        n = dtype.itemsize // (1 if kind == "S" else 4)
        values = ["", "a", "Z", "0", " ", "a b", "a\0b", "~" * n, "\t\n", "-1"]
        if kind == "U":
            return np.array(values + ["\u00e9", "\u4e2d\u6587", "\U0001f600", "\u0130"], dtype)
        return np.array([v.encode() for v in values] + [b"\xff\x80"], dtype)
    if kind == "O":
        values = [0, 1, -3, 2**70, -(2**64), 1.5, -0.0, float("inf"), True, 1 + 2j]
        return _objects(values)
    if dtype.names is not None:
        fields = {name: special(dtype.fields[name][0].base) for name in dtype.names}
        out = np.zeros(max(len(v) for v in fields.values()), dtype)
        for name, values in fields.items():
            target = out[name]
            target[...] = np.resize(values, target.shape)
        return out
    if kind == "V":
        n = dtype.itemsize
        patterns = [bytes(n), bytes([255]) * n, bytes(range(n)), b"\x01" + bytes(max(n - 1, 0))]
        return np.array([p[:n] for p in patterns], dtype)
    raise TypeError(f"no special values for {dtype!r}")


def _objects(values, shape=None):
    out = np.empty(len(values), object)
    for i, v in enumerate(values):
        out[i] = v
    return out if shape is None else out.reshape(shape)


def sample(dtype, shape, rng):
    """Random array of ordinary values: finite, valid, of mixed magnitude."""
    dtype = np.dtype(dtype)
    shape = (shape,) if isinstance(shape, int) else tuple(shape)
    size = int(np.prod(shape, dtype=int))
    kind = dtype.kind
    if isinstance(dtype, StringDType):
        lengths = rng.choice(
            [0, 1, 5, 15, 16, 40, 300], size, p=[0.1, 0.2, 0.3, 0.1, 0.1, 0.15, 0.05]
        )
        return np.array([_random_text(rng, n) for n in lengths] or [], dtype).reshape(shape)
    if kind == "b":
        return rng.integers(0, 2, shape).astype(dtype)
    if kind in "iu":
        # Uniform in the number of bits, so that small values are common too.
        info = np.iinfo(dtype)
        values = rng.integers(info.min, info.max, shape, dtype.newbyteorder("="), endpoint=True)
        shift = rng.integers(0, dtype.itemsize * 8, shape).astype(values.dtype)
        return np.asarray(values >> shift).astype(dtype)
    if kind == "f":
        values = rng.standard_normal(shape) * 2.0 ** rng.integers(-6, 7, shape)
        return np.asarray(values).astype(dtype)
    if kind == "c":
        out = np.empty(shape, dtype)
        out.real = sample(out.real.dtype, shape, rng)
        out.imag = sample(out.imag.dtype, shape, rng)
        return out
    if kind in "mM":
        ticks = rng.integers(-(10**6), 10**6, shape, np.int64) >> rng.integers(0, 20, shape)
        return np.asarray(ticks).view(dtype.newbyteorder("=")).astype(dtype)
    if kind in "SU":
        n = dtype.itemsize // (1 if kind == "S" else 4)
        values = [_random_text(rng, k, ascii=kind == "S") for k in rng.integers(0, n + 1, size)]
        return np.array(values, dtype).reshape(shape)
    if kind == "O":
        values = []
        for k in rng.integers(0, 4, size):
            v = int(rng.integers(-1000, 1000))
            values.append(v if k < 2 else v / 8 if k == 2 else v * 10**20)
        return _objects(values, shape)
    if dtype.names is not None:
        out = np.zeros(shape, dtype)
        for name in dtype.names:
            target = out[name]
            target[...] = sample(dtype.fields[name][0].base, target.shape, rng)
        return out
    if kind == "V":
        return np.frombuffer(rng.bytes(size * dtype.itemsize), dtype).reshape(shape).copy()
    raise TypeError(f"no samples for {dtype!r}")


def _random_text(rng, n, ascii=False):
    alphabet = "abcxyzABC019 _-." if ascii else "abcXYZ019 _-.\u00e9\u00df\u4e2d\U0001f600"
    return "".join(alphabet[i] for i in rng.integers(0, len(alphabet), int(n)))
