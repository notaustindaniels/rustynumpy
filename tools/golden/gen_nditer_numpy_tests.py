"""Golden cases for nditer: every iterator that NumPy's own tests make.

Runs the test files with an `nditer` that records a session with the same arguments, before
the test goes on with its own one.
"""

import os
import sys

import golden

from golden import *  # noqa: F403  (must come before numpy)
import numpy as np
import pytest

from nditer_sessions import attempt, nested, session

NDITER, NESTED = np.nditer, np.nested_iters
g = Golden("core", "nditer_numpy_tests", duplicates="skip")
objects = Golden("core", "nditer_numpy_tests_object", duplicates="skip")
times = Golden("core", "nditer_numpy_tests_times", duplicates="skip")
nested_cases = Golden("core", "nditer_nested", duplicates="skip")
skipped = {}
seen = {}
NAMES = "op flags op_flags op_dtypes order casting op_axes itershape buffersize".split()
NESTED_NAMES = "op axes flags op_flags op_dtypes order casting buffersize".split()
MAX_BYTES = 20000


def roots(operands):
    out = []
    for a in operands:
        if isinstance(a, np.ndarray):
            root = golden._root(a)
            if not any(root is r for r in out):
                out.append(root)
    return out


def choose_writes(operands, op_flags):
    """What to write: the values of another operand, or numbers."""
    nop = len(operands)
    if op_flags and isinstance(op_flags[0], str):
        op_flags = [op_flags] * nop
    op_flags = op_flags or [["writeonly" if a is None else "readonly"] for a in operands]
    writes = []
    for i, flags in enumerate(op_flags[:nop]):
        if not {"writeonly", "readwrite"} & set(flags):
            continue
        a = operands[i]
        sources = [
            j for j in range(nop)
            if j != i and operands[j] is not None and not set(op_flags[j]) & {"writeonly", "virtual"}
        ]
        number = a is None or a.dtype.kind in "iufc"
        if not sources:
            if number or a.dtype.kind in "bO":
                writes.append((i, "set", 3))
        elif a is not None and a.dtype.names or operands[sources[0]].dtype.names:
            continue
        elif "readwrite" in flags and number and operands[sources[0]].dtype.kind in "iufc":
            writes.append((i, "add", sources[0]))
        else:
            writes.append((i, "copy", sources[0]))
    return writes


def tuples(v):
    return [tuples(x) for x in v] if isinstance(v, (list, tuple)) else v


def record(args, kwargs, names, original):
    config = dict(zip(names, args)) | kwargs
    operands = config.pop("op")
    operands = list(operands) if isinstance(operands, (list, tuple)) else [operands]
    if any(isinstance(a, NDITER) for a in operands):
        return
    operands = [a if a is None else np.asanyarray(a) for a in operands]
    if any(type(a) is not np.ndarray for a in operands if a is not None):
        return count("subclass")
    test = os.environ["PYTEST_CURRENT_TEST"].split("::")[1].split("[")[0].split(" ")[0]
    seen[test] = seen.get(test, 0) + 1
    # Tests with loops over all dtypes, orders and buffer sizes.
    every = 23 if "copy_casts" in test else 3 if "_order" in test else 11 if "reuse" in test else 1
    if seen[test] % every:
        return count("sampled")
    if sum(a.nbytes for a in roots(operands)) > MAX_BYTES:
        return count("large in " + test)
    config = {k: tuples(v) for k, v in config.items() if v is not None}
    dtypes = config.get("op_dtypes")
    try:
        if isinstance(dtypes, list) and len(dtypes) == 1 and dtypes[0] is None:
            config["op_dtypes"] = [None]
        elif isinstance(dtypes, (list, tuple)):
            config["op_dtypes"] = [None if d is None else np.dtype(d) for d in dtypes]
        elif dtypes is not None:
            config["op_dtypes"] = [np.dtype(dtypes)]
    except TypeError:
        return count("dtype")
    if config.get("casting") == "noon" or dtypes is not None and len(config["op_dtypes"]) == 1 < len(operands):
        return count("Python")  # about the conversion of the arguments
    dtypes = [a.dtype for a in operands if a is not None] + config.get("op_dtypes", [])
    if any(d is not None and d.char in "gG" for d in dtypes):
        return count("longdouble")  # another size in the port
    if any(a is not None and a.dtype == "O" and "{" in repr(a) for a in operands):
        return count("dict")  # the testkit has none
    saved = [(r, r.copy()) for r in roots(operands)]
    writes = attempt(choose_writes, operands, config.get("op_flags"))
    if isinstance(writes, tuple):
        writes = []
    flags = config.get("flags", [])
    try:
        if names is NESTED_NAMES:
            axes = config.pop("axes")
            nested_cases.case("nested", nested, operands, axes, config, 60, writes, mutates=[0])
        else:
            script = [("info",), ("layouts",), ("walk", 2, [])]
            if "writemasked" not in str(config.get("op_flags")):
                script += [("copy", 3, [])]  # NumPy may crash with a mask
            script += [("walk", 40, writes), ("next",), ("outputs",), ("reset",), ("info",)]
            if "external_loop" not in flags:
                script += [("goto", 1), ("walk", 3, []), ("goto", -1)]
            if "ranged" in flags:
                script += [("range", 1, 4), ("walk", 3, []), ("range", 2, 1)]
            script += [("close",), ("info",)]
            # Conversions that other parts of the port are responsible for.
            converts = any(d is not None for d in config.get("op_dtypes", []))
            kinds = {d.kind for d in dtypes if d is not None} if converts else set()
            target = objects if "O" in kinds else times if kinds & {"m", "M"} else g
            target.case("session", session, operands, config, script, mutates=[0])
    except (golden.Unencodable, KeyError) as e:
        count(str(e)[:60])
    finally:
        for r, content in saved:
            if r.flags.writeable:
                r[...] = content


def count(reason):
    skipped[reason] = skipped.get(reason, 0) + 1


def nditer(*args, **kwargs):
    record(args, kwargs, NAMES, NDITER)
    return NDITER(*args, **kwargs)


def nested_iters(*args, **kwargs):
    record(args, kwargs, NESTED_NAMES, NESTED)
    return NESTED(*args, **kwargs)


class Patch:
    """Our functions during the tests, NumPy's while a session runs."""

    def __enter__(self):
        np.nditer, np.nested_iters = nditer, nested_iters

    def __exit__(self, *_):
        np.nditer, np.nested_iters = NDITER, NESTED


# The recorded arguments are referred to for a while.
np.testing.HAS_REFCOUNT = False
folder = golden.pathlib.Path(np.__file__).parent / "_core" / "tests"
with Patch():
    files = ["test_nditer.py", "test_mem_overlap.py", "test_stringdtype.py"]
    names = [str(folder / f) for f in files]
    limits = "not signature and not refcount and not too_large and not large_reduce and not arbitrary_number"
    options = ["-q", "-p", "no:cacheprovider", "--no-header", "-k"]
    status = [
        pytest.main([names[0], *options, limits]),
        pytest.main([names[1], *options, "iter"]),
        pytest.main([names[2], *options, "iter"]),
    ]
print(status, skipped, {k: v for k, v in seen.items() if v > 100})
sys.stdout.flush()
g.save()
objects.save()
times.save()
nested_cases.save()
