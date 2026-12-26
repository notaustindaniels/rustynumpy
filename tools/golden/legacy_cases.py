"""What the generators for poly1d, matrix and container share."""

import re

import golden
import numpy as np

NUMBERS = [np.dtype(c) for c in "?bBhHiIlLqQefdFD"]
SWAPPED = [np.dtype(c) for c in (">i2", ">u4", ">f4", ">f8", ">c8", ">c16")]
OTHERS = [np.dtype(c) for c in ("S3", "U3", "M8[s]", "m8[s]", ">M8[D]", "O", "i4,f8", "V3")]
OTHERS.append(golden.StringDType())


class Cases(golden.Golden):
    """Records without the addresses of objects in messages, and with one text for all syntax
    errors, which come from Python and not from NumPy."""

    def call(self, op, fn, *args, **kwargs):
        def run(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except SyntaxError:
                raise SyntaxError("invalid syntax (<unknown>, line 1)") from None
            except Exception as e:
                text = str(e)
                clean = re.sub(r" at 0x[0-9a-f]+>", ">", text)
                if clean == text:
                    raise
                raise type(e)(clean) from None

        try:
            return self.case(op, run, *args, **kwargs)
        except golden.Unencodable as e:
            assert "cannot record" in str(e), e
        return None


def values(dtype, shape, base=1):
    """Numbers without a pattern, not all of them positive."""
    dtype = np.dtype(dtype)
    n = int(np.prod(shape, dtype=int))
    x = np.array([(base + 7 * i + i * i) % 100 for i in range(n)], "i8")
    if dtype.names:
        out = np.zeros(n, dtype)
        for name in dtype.names:
            out[name] = x
    elif dtype.kind == "V":
        out = np.frombuffer((x[:, None] * [1, 3, 5]).astype("u1").tobytes(), dtype).copy()
    elif dtype.kind in "fc":
        # Products are exact, so that it does not matter whether the CPU rounds them once or twice.
        out = x * 0.375 - 5
        if dtype.kind == "c":
            out = out + 1j * (x[::-1] * 0.25)
        out = out.astype(dtype)
    elif dtype.char == "?":
        out = x % 3 != 0
    else:
        out = x.astype(dtype)
    return out.reshape(shape)
