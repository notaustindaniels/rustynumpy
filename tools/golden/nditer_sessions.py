"""Sessions with an `nditer`: a script of steps, whose observations are the result.

Shared by the generators for nditer. `crates/core/tests/nditer/session.rs` is the same in Rust.
"""

import ctypes
import os
import re
import tempfile

import golden

from golden import *  # noqa: F403  (must come before numpy)
import numpy as np

LIBC = ctypes.CDLL(None)
# The generator for NumPy's tests replaces the names in the module.
NDITER, NESTED = np.nditer, np.nested_iters


def attempt(f, *args):
    """Result of a call, or its error as a tuple."""
    try:
        return f(*args)
    except Exception as e:
        return "Err", type(e).__name__, str(e)


def address(a):
    return a.__array_interface__["data"][0]


def place(v, operand):
    """Where a value is: offset in the operand (None in a buffer), and its stride."""
    offset = None
    if operand is not None:
        low, high = golden._extent(operand)
        p = address(v)
        # An empty operand gives values without elements.
        # The port knows no strings with another arena.
        if (low <= p < high or v.size == 0) and v.dtype.char != "T":
            offset = p - address(operand) if v.size else 0
    stride = v.strides[0] if v.ndim and v.size > 1 else None
    return offset, stride


def debug_text(it):
    """What `debug_print` prints, without addresses."""
    with tempfile.TemporaryFile() as f:
        LIBC.fflush(None)
        saved = os.dup(1)
        os.dup2(f.fileno(), 1)
        try:
            it.debug_print()
            LIBC.fflush(None)
        finally:
            os.dup2(saved, 1)
            os.close(saved)
        f.seek(0)
        text = f.read().decode()
    text = re.sub(r"0x[0-9a-f]+", "P", text)
    # Data of the conversions, which are other ones in the port.
    text = re.sub(r"(TransferData:) .*", r"\1", text)
    if "IterSize: 1\n" in text:
        # Not initialised.
        text = re.sub("Index Stride: .*", "Index Stride:", text)
    if "IterSize: 0\n" in text:
        text = re.sub(r"User/buffer ptrs:.*", "User/buffer ptrs:", text)
    # NumPy forgets what is written to such a part of a chunk; the port does not.
    text = text.replace("REDUCE OuterSize: 0\n", "REDUCE OuterSize: 1\n")
    if "DELAYBUF" in text:
        names = "BufIterEnd|REDUCE Pos|REDUCE OuterSize|REDUCE Outer Ptrs|User/buffer ptrs"
        text = re.sub(f"({names}):.*", r"\1:", text)
    return text


class Session:
    def __init__(self, it, operands, config):
        self.it = it
        self.config = config
        self.nop = it.nop
        flags = config.get("flags", [])
        self.buffered = "buffered" in flags
        # NumPy does not compute the index of buffered iterators.
        self.index = not self.buffered and it.has_index
        op_flags = config.get("op_flags") or [[]] * self.nop
        if op_flags and isinstance(op_flags[0], str):
            op_flags = [op_flags] * self.nop
        # Nothing has been written yet to outputs, for which the port has zeros.
        self.outputs = []
        for i, (a, f) in enumerate(zip(operands, op_flags)):
            array = self.operand(i)
            output = a is None or "writeonly" in f and array is not a
            fresh = output and array is not None and array.flags.writeable
            if fresh and not array.dtype.hasobject:
                array[...] = np.zeros((), array.dtype)
            if a is None or "writeonly" in f:
                self.outputs.append(i)
        self.clear_buffers()

    def clear_buffers(self):
        """Fill new buffers of outputs with zeros. The iterator must be at the start of them."""
        it = self.it
        if not self.buffered or it.finished or it.has_delayed_bufalloc or it.itersize == 0:
            return
        size = re.search("BufferSize: (.*)", debug_text(it))
        if size is None:
            return  # the outer one of nested iterators
        for i in self.outputs:
            v = it[i]
            if place(v, self.operand(i))[0] is None and not it.dtypes[i].hasobject:
                ctypes.memset(address(v), 0, int(size[1]) * it.dtypes[i].itemsize)

    def operand(self, i):
        operands = attempt(lambda: self.it.operands)
        if type(operands[0]) is str:
            return None
        return operands[i]

    def observe(self, record, writes, step):
        it = self.it
        values = [it[i] for i in range(self.nop)]
        for i, v in enumerate(values):
            data, places = record[1][i]
            data.append(v.copy().reshape(-1))
            places.append((v.size, *place(v, self.operand(i))))
        if self.index:
            record[2].append(it.index)
        if it.has_multi_index:
            record[3].append(it.multi_index)
        record[4].append(it.iterindex)
        for op, kind, source in writes:
            target = values[op]
            if kind == "set":
                target[...] = step % 100 + source
            elif kind == "copy":
                np.copyto(target, values[source], casting="unsafe")
            elif kind == "add":
                np.add(target, values[source], out=target, casting="unsafe")

    def start(self):
        return [None, [([], []) for _ in range(self.nop)], [], [], []]

    @staticmethod
    def finish(record):
        for i, (data, places) in enumerate(record[1]):
            record[1][i] = np.concatenate(data) if data else None, places
        return tuple(record)

    def walk(self, limit, writes, advance=None):
        """Go on to the end, or `limit` steps."""
        record = self.start()

        def run():
            step = 0
            while not self.it.finished and step < limit:
                self.observe(record, writes, step)
                self.it.iternext()
                step += 1
            return self.it.finished

        record[0] = attempt(run)
        return self.finish(record)

    def info(self):
        it = self.it
        names = "ndim nop shape itersize iterrange dtypes has_index has_multi_index "
        names += "has_delayed_bufalloc iterationneedsapi finished iterindex multi_index"
        out = [attempt(getattr, it, name) for name in names.split()]
        known = attempt(lambda: self.index or not it.has_index)
        out.append(attempt(lambda: it.index) if known else None)
        return tuple(out)

    def layouts(self):
        def describe(a):
            if a is None:
                return None
            return a.dtype, a.shape, a.strides if a.size else None, a.flags.writeable

        def view(i, v):
            operand = self.operand(i)
            strides = tuple(s if n > 1 else None for n, s in zip(v.shape, v.strides))
            offset = None if operand is None else address(v) - address(operand)
            return v.dtype, v.shape, strides if v.size else None, offset if v.size else None

        operands = attempt(lambda: [describe(self.operand(i)) for i in range(self.nop)])
        if self.unknown_views():
            return operands, None
        views = attempt(lambda: [view(i, v) for i, v in enumerate(self.it.itviews)])
        return operands, views

    def unknown_views(self):
        return any(self.operand(i) is None for i in range(self.nop))

    def step(self, name, *args):
        it = self.it
        if name in ("walk", "info", "layouts"):
            return getattr(self, name)(*args)
        if name == "debug":
            return debug_text(it)
        if name == "outputs":
            return [None if a is None else a.copy("K") for a in it.operands]
        if name == "goto":
            it.iterindex = args[0]
        elif name == "range":
            it.iterrange = args
        elif name == "set_index":
            it.index = args[0]
        elif name == "set_multi_index":
            it.multi_index = args
        elif name == "copy":
            other = Session.__new__(Session)
            other.__dict__.update(self.__dict__, it=it.copy())
            other.clear_buffers()
            out = other.walk(*args)
            other.it.close()
            return out
        elif name == "iternext":
            return it.iternext()
        elif name == "next":
            values = next(it, None)
            if values is None:
                return None
            values = values if isinstance(values, tuple) else (values,)
            values = [v.copy() for v in values]
            return values, attempt(lambda: it.iterindex)
        elif name == "reset":
            delayed = it.has_delayed_bufalloc
            it.reset()
            if delayed:
                self.clear_buffers()
        elif name == "set_value":
            it[args[0]] = args[1]
        else:
            getattr(it, name)(*args)


def convert(config):
    """Arguments of the constructor; positions in `op_axes` are integers or None."""
    return dict(config)


def session(operands, config, script):
    it = NDITER(list(operands), **convert(config))
    s = Session(it, operands, config)
    out = [attempt(s.step, *step) for step in script]
    del s, it
    return out


def nested(operands, axes, config, limit, writes):
    """The steps of the innermost iterator, for all positions of the outer ones."""
    its = NESTED(list(operands), axes, **convert(config))
    s = [Session(it, operands, config) for it in its]
    record = s[-1].start()

    def level(k):
        while not its[k].finished and len(record[4]) < limit:
            if k + 1 == len(its):
                s[k].observe(record, writes, len(record[4]))
            else:
                level(k + 1)
            its[k].iternext()

    record[0] = attempt(level, 0)
    out = [x.info() for x in s], s[-1].layouts()[0], s[-1].finish(record)
    outputs = [None if a is None else a.copy("K") for a in its[0].operands]
    for it in its:
        it.close()
    return *out, outputs
