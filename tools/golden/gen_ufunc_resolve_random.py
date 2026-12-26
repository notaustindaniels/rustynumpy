"""Random calls of `ufunc.resolve_dtypes` for every public ufunc.

`UFUNC_RANDOM_CASES`, `UFUNC_RANDOM_SEED` and `UFUNC_RANDOM_DTYPES="M8[ns] S3"` make a sweep (do
not commit its file). It also uses signatures and `longlong`. NumPy keeps the loops it found and
prefers them later, so that some of these results differ from those of a new process.
"""

import os

from golden import *  # must come before numpy
import numpy as np

g = Golden("core", "ufunc_resolve_random", duplicates="skip")
rng = np.random.default_rng(int(os.environ.get("UFUNC_RANDOM_SEED", 77)))
UFUNCS = sorted({v.__name__: v for v in vars(np).values() if isinstance(v, np.ufunc)}.items())
CASES = int(os.environ.get("UFUNC_RANDOM_CASES", 0))
NUMBERS = [np.dtype(c) for c in "?bBhHiIlLefdFD" + ("qQ" if CASES else "")] + [np.dtype(">" + c) for c in "ildD"]
OTHERS = [np.dtype(c) for c in os.environ.get("UFUNC_RANDOM_DTYPES", "").split()]
COMPARISONS = ["equal", "not_equal", "less", "less_equal", "greater", "greater_equal"]
WEAK = [int, float, complex]


def pick(items):
    return items[int(rng.integers(0, len(items)))]


def dtype():
    return pick(OTHERS if OTHERS and rng.random() < 0.5 else NUMBERS)


while len(g.lines) < (CASES or 1500):
    name, ufunc = pick(UFUNCS)
    args = [dtype() if rng.random() < 0.7 else pick(WEAK) for _ in range(ufunc.nin)]
    args += [dtype() if rng.random() < 0.2 else None for _ in range(ufunc.nout)]
    kwargs = {}
    if rng.random() < 0.4:
        kwargs["casting"] = pick(["no", "equiv", "safe", "same_kind", "unsafe"])
    if rng.random() < 0.2:
        kwargs["reduction"] = True
        if rng.random() < 0.8:
            args = [pick([None, dtype()]), dtype(), None][: len(args)]
    if CASES and rng.random() < 0.15:
        kwargs["signature"] = tuple(pick([None, dtype()]) for _ in args)
    if len(args) != ufunc.nargs or "reduction" in kwargs and any(t in WEAK for t in args):
        continue  # NumPy crashes for numbers in a reduction
    if name in COMPARISONS and int in args:
        continue  # they have loops of their own
    try:
        ufunc.resolve_dtypes(tuple(args), **kwargs)
    except Exception as e:
        if ("signature" in kwargs or "reduction" in kwargs) and "loop" in str(e).lower():
            continue  # the message depends on earlier calls
    g.case(name, lambda d, **k: ufunc.resolve_dtypes(d, **k), tuple(args), **kwargs)
g.save()
