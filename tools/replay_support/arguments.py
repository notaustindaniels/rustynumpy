"""Reconstruct recorded inputs when generating them again would change them.

A seed is insufficient for np.empty(), and some drivers generate matrices
with a previous floating point result. Use the recorded bits in these cases.
All decoded values go back through the original, independent encoder. Only
byte-for-byte matches of the entire argument graph count as a replay.
"""

import base64
import builtins
import collections
import ctypes
import datetime
import gzip
import json
import struct

import numpy as np


def binary(text):
    return base64.b64decode(text, validate=True)


def number(bits):
    return struct.unpack(">d", bytes.fromhex(bits))[0]


def dtype(spec):
    if isinstance(spec, str):
        if spec.endswith("[generic]"):
            spec = spec.removesuffix("[generic]")
        return np.dtype(spec)
    if "fields" in spec:
        fields = spec["fields"]
        return np.dtype(
            {
                "names": [value(n) for n, _, _, _ in fields],
                "titles": [value(t) for _, t, _, _ in fields],
                "formats": [dtype(dt) for _, _, dt, _ in fields],
                "offsets": [offset for *_, offset in fields],
                "itemsize": spec["size"],
            },
            align=spec["aligned"],
        )
    if "vstring" in spec:
        options = spec["vstring"]
        kw = {"coerce": options["coerce"]}
        if "na" in options:
            kw["na_object"] = value(options["na"])
        return np.dtypes.StringDType(**kw)
    return np.dtype((dtype(spec["base"]), tuple(spec["shape"])))


def width(dt):
    # x87 values in the recording are losslessly narrowed to float64.
    return 2 if dt.char in "gG" else 1


def native(data, dt):
    if width(dt) == 1:
        return data
    x = np.frombuffer(data, np.dtype("d").newbyteorder(dt.byteorder))
    return x.astype(np.dtype("g").newbyteorder(dt.byteorder)).tobytes()


def strides(dt, steps):
    return tuple(width(dt) * step for step in steps) if steps is not None else None


def block(spec, hint):
    if "own" in spec:
        t, shape, steps = spec["own"]
        dt = dtype(t)
        root = np.ndarray(tuple(shape), dtype=dt, strides=strides(dt, steps))
    elif "d" in spec:
        dt = dtype(spec["d"])
        root = np.empty(spec["n"], dt)
    else:
        # The root of a non-owning input need not occur in the arguments.
        # Give it exactly the saved extent and alignment. Never put raw
        # input bytes into memory containing object pointers.
        dt = hint if width(hint) == 2 else np.dtype("B")
        size = len(binary(spec["x"])) * width(dt)
        buf = bytearray(size + 16)
        address = ctypes.addressof(ctypes.c_char.from_buffer(buf))
        offset = (spec.get("mis", 0) - address) % 16
        root = np.ndarray(size // dt.itemsize, dt, buffer=buf, offset=offset)
    if "strs" in spec:
        flat = root.ravel("K")
        for i, v in enumerate(spec["strs"]):
            flat[i] = dt.na_object if v is None else value(v)
    elif "objs" in spec:
        if dt.char != "O":
            raise ValueError("structured object buffer")
        flat = root.ravel("K")
        for i, obj in enumerate(spec["objs"]):
            flat[i] = value(obj)
    elif dt.hasobject or dt.char == "T":
        raise ValueError("raw pointer encoding")
    else:
        data = native(binary(spec["x"]), dt)
        if len(data) != root.nbytes or not (
            root.flags.c_contiguous or root.flags.f_contiguous
        ):
            raise ValueError("invalid recorded root size")
        if data:
            root.ravel("K").view("B")[:] = np.frombuffer(data, "B")
    return root


class Buffers:
    def __init__(self, specs):
        self.specs = specs
        self.roots = {}

    def __call__(self, arg):
        dt = dtype(arg["d"])
        if arg.get("scalar"):
            if dt.hasobject or dt.char == "T":
                raise ValueError("nontrivial scalar")
            return np.frombuffer(native(binary(arg["x"]), dt), dt)[0]
        i = arg["buf"]
        if i not in self.roots:
            self.roots[i] = block(self.specs[i], dt)
        a = self.roots[i]
        if not arg.get("own"):
            if (
                a.dtype.hasobject or dt.hasobject or "T" in (dt.char, a.dtype.char)
            ) and a.dtype != dt:
                raise ValueError("inconsistent object array view")
            a = np.ndarray(
                tuple(arg["sh"]),
                dt,
                buffer=a,
                offset=width(dt) * arg.get("off", 0),
                strides=strides(dt, arg.get("st")),
            )
        if arg.get("ro"):
            a.flags.writeable = False
        return a


def value(item, buffers=None):
    if isinstance(item, list):
        return [value(v, buffers) for v in item]
    if not isinstance(item, dict):
        return item
    if "a" in item:
        return buffers(item["a"])
    if "dtype" in item:
        return dtype(item["dtype"])
    if "type" in item:
        parts = item["type"].split(".")
        if parts[0] == "np":
            return getattr(np.dtypes if len(parts) == 3 else np, parts[-1])
        return getattr(builtins, parts[0])
    if "ufunc" in item:
        return getattr(np, item["ufunc"])
    if "t" in item:
        if "name" in item:
            raise ValueError("named tuple")
        return tuple(value(v, buffers) for v in item["t"])
    if "m" in item:
        return {value(k, buffers): value(v, buffers) for k, v in item["m"]}
    if "s" in item:
        return slice(*value(item["s"], buffers))
    if "k" in item:
        return {"ellipsis": Ellipsis, "novalue": np._NoValue}[item["k"]]
    if "f" in item:
        return number(item["f"])
    if "c" in item:
        return complex(*map(number, item["c"]))
    if "i" in item:
        return int(item["i"])
    if "u" in item:
        return "".join(map(chr, item["u"]))
    if "b" in item:
        return binary(item["b"])
    for kind in ("date", "datetime", "timedelta"):
        if kind in item:
            return getattr(datetime, kind)(*item[kind])
    raise ValueError("unknown argument encoding")


def decode(record):
    buffers = Buffers(record.get("bufs", []))
    args = value(record["args"], buffers)
    kw = {k: value(v, buffers) for k, v in record.get("kw", {}).items()}
    return args, kw


def identity(f):
    """Group repeated definitions of a callback with the same bound values."""
    # Bound methods such as np.fmax.at create a fresh wrapper on lookup.
    if isinstance(getattr(f, "__self__", None), np.ufunc):
        return id(f.__self__), f.__name__
    if not hasattr(f, "__code__"):
        return id(f)
    code = f.__code__
    # Equivalent lambdas on different lines (e.g. stable argsort) share
    # all of these, even though the code objects have distinct locations.
    return (
        id(f.__globals__),
        code.co_code,
        code.co_names,
        code.co_consts,
        code.co_varnames,
        code.co_freevars,
        code.co_flags,
        code.co_argcount,
        code.co_kwonlyargcount,
        code.co_exceptiontable,
        repr(f.__defaults__),
        repr(f.__kwdefaults__),
        tuple(repr(cell.cell_contents) for cell in f.__closure__ or ()),
    )


# These drivers calculate arguments from earlier calls, use uninitialized
# output arrays, or rely on conversions which may consume different amounts
# of randomness. Their callbacks are stateless for a fixed operation.
DIRECT = {
    "arith_random_v3",
    "arith_random_v4",
    "casting_random",
    "casting_structured",
    "dtype_ops",
    "index_fuzz",
    "reductions_numpy_tests",
    "ufunc_at_late",
    "ufunc_fused",
    "ufunc_settled",
    "lib_numpy_tests",
    "statistics_numpy_tests",
}


def binding(topic, bound, args, kw):
    """Select the original mutation contract for the restored arguments."""
    if len(bound) == 1:
        return next(iter(bound.values()))
    if len({key[0] for key in bound}) != 1:
        return None
    fn = next(iter(bound.values()))[0]
    if topic.startswith("arith_random_"):
        keys = [i for i, arg in enumerate(args) if isinstance(arg, np.ndarray)]
        if "out" in kw:
            keys.append("out")
        mutates = tuple(keys)
    elif topic == "statistics_numpy_tests":
        mutates = tuple(fn.__globals__["mutated"](args, kw))
    elif topic == "linalg_mixed" and "out" in kw:
        mutates = (1, 2, "out") if args[0] in ("solve", "solve1") else (1, "out")
    elif topic == "linalg_spectral_gufuncs" and "out" in kw:
        out = kw["out"]
        outputs = out if isinstance(out, tuple) else (out,)
        alias = any(v is not None and np.shares_memory(args[1], v) for v in outputs)
        mutates = (1, "out") if alias else "out"
    else:
        return None
    return bound.get((identity(fn), repr(mutates)))


def bind(golden):
    """Use a driver's own callback for additional calls with saved arguments."""
    case = golden.Golden.case
    save = golden.Golden.save
    memory = golden._Memory

    class RecordedMemory(memory):
        def fill_padding(self):
            # Directly restored blocks already contain the recorded padding.
            # Filling again can overwrite bytes from the original input.
            pass

    def collect(self, op, fn, /, *args, mutates=(), **kw):
        if self.topic in DIRECT or self.crate == "linalg":
            if not hasattr(self, "bindings"):
                self.bindings = collections.defaultdict(dict)
            key = op, len(args), tuple(sorted(kw))
            self.bindings[key][identity(fn), repr(mutates)] = fn, mutates
        return case(self, op, fn, *args, mutates=mutates, **kw)

    def finish(self):
        if hasattr(self, "bindings"):
            missing = collections.Counter()
            calls = 0
            with gzip.open(golden.path(self.crate, self.topic)) as f:
                for line in f:
                    row = json.loads(line)
                    inputs = {
                        k: row[k] for k in ("op", "args", "kw", "bufs") if k in row
                    }
                    if golden._dumps(inputs) in self.seen:
                        continue
                    op = row["op"]
                    key = op, len(row["args"]), tuple(sorted(row.get("kw", {})))
                    bound = self.bindings.get(key, {})
                    try:
                        args, kw = decode(inputs)
                    except (
                        ValueError,
                        KeyError,
                        TypeError,
                        IndexError,
                        OverflowError,
                    ) as exc:
                        missing[op, str(exc)[:90]] += 1
                        continue
                    chosen = binding(self.topic, bound, args, kw)
                    if chosen is None:
                        missing[op, f"{len(bound)} bindings"] += 1
                        continue
                    fn, mutates = chosen
                    try:
                        golden._Memory = RecordedMemory
                        case(self, op, fn, *args, mutates=mutates, **kw)
                    except golden.Unencodable as exc:
                        missing[op, str(exc)[:90]] += 1
                        continue
                    finally:
                        golden._Memory = memory
                    calls += 1
            print(self.topic, calls, "additional calls", missing)
        return save(self)

    golden.Golden.case = collect
    golden.Golden.save = finish
