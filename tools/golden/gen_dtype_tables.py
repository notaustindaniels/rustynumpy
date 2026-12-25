"""Safe casts and promotion between all dtype classes of NumPy.

long double is left out: it is wider than double in the NumPy that runs this script,
but not in rustynumpy.
"""

import golden
import numpy as np

CHARS = "?bBhHiIlLqQefdFDOSUVMmT"


def instance(char):
    if char == "T":
        return np.dtypes.StringDType()
    return np.dtype({"S": "S3", "U": "U3", "V": "V3", "M": "M8[s]", "m": "m8[s]"}.get(char, char))


def promoted(a, b):
    try:
        return np.promote_types(a, b).char
    except TypeError:
        return None


def records():
    for a in CHARS:
        for b in CHARS:
            x, y = instance(a), instance(b)
            # "S" stands for whatever length is needed. (np.dtypes.BytesDType does not:
            # can_cast says yes to classes if any instance could be cast safely.)
            safe = np.can_cast(x, b if b in "SUV" else y, "safe")
            yield {"from": a, "to": b, "safe": safe, "promoted": promoted(x, y)}


golden.write_records("core", "dtype_tables", records())
