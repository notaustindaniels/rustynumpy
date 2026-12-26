"""Golden cases for crates/core/src/raw/buffer.rs: np.frombuffer."""

import contextlib

import golden
import numpy as np
from golden import Golden

d = np.dtype
g = Golden("core", "raw_buffer", duplicates="skip")
data = bytes(g.rng.integers(0, 256, 240, "u1"))
MORE = [d("S"), d("U"), d("V"), d([]), d((">i2", (2, 3))), d(("i4", (0,))), d((("u1", (2,)), (3,))), d(">f8"), d(">U2")]
MORE += [d([("a", "u1"), ("b", ">c8")]), d((float, (1,) * 63)), d((float, (1,) * 64))]


def frombuffer(buffer, *args, **kw):
    g.case("frombuffer", np.frombuffer, buffer, *args, **kw)


for dtype in golden.ALL_DTYPES + MORE:
    with contextlib.suppress(golden.Unencodable):
        frombuffer(data, dtype)
        for count in (-1, -5, 0, 1, 2, 3, 1000, 2**61, 2**62, 2**63 - 1):
            if dtype.itemsize == 0 and count > 1000:
                continue  # allowed, but nobody can look at the elements
            for offset in (0, 1, 16, 239, 240, 241, -1):
                frombuffer(data[:16] if dtype.itemsize > 100 else data, dtype, count=count, offset=offset)
frombuffer(data)
frombuffer(b"")
frombuffer(b"", "u1")
frombuffer(b"", "u1", count=0)
frombuffer(b"", "u1", count=1)
frombuffer(b"", offset=1)
frombuffer(b"abc")

# Arrays share their memory.
a = np.arange(24.0)
frombuffer(a, "i4")
frombuffer(a, "V24", offset=8)
frombuffer(a[2:9])
frombuffer(a[2:9], offset=8, count=2)
frombuffer(a.reshape(4, 6), "f8")
frombuffer(a.reshape(4, 6)[1:3], "i8")
frombuffer(a[::2])
frombuffer(a.reshape(4, 6).T)
frombuffer(np.asfortranarray(np.arange(1.0)))
r = np.arange(6, dtype="i2")
r.flags.writeable = False
frombuffer(r, "u1")
w = np.arange(6, dtype="i2")
v = w.view()
v.flags.writeable = False
frombuffer(v, "u1")
frombuffer(np.array(1.5), "u1")
frombuffer(np.zeros((0, 3)), "u1")
g.save()
