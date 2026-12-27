"""Diagnose an optimizer disagreement in a fresh process after the test run.

Leave the installed SciPy code, tests and pytest results alone. Record the
solver inputs and the intermediate values on return from the sparse Newton
steps. Keep bit patterns, not rounded decimal strings. See docs/DOWNSTREAM.md.
"""

import argparse
import hashlib
import json
import platform
import random
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize.tests.test_linprog import (
    TestLinprogIPSparse,
    TestLinprogIPSparsePresolve,
)
from threadpoolctl import threadpool_info


def serial(value):
    if isinstance(value, np.ndarray | np.generic):
        if value.dtype.hasobject:
            raise TypeError("expected plain numeric storage")
        return [value.dtype.str, value.shape, value.tobytes().hex()]
    if isinstance(value, float):
        return value.hex()
    if isinstance(value, int | bool) or value is None:
        return value
    if isinstance(value, tuple):
        return [serial(item) for item in value]
    if hasattr(value, "indptr"):
        return {
            attr: serial(getattr(value, attr))
            for attr in ("shape", "indptr", "indices", "data")
        }
    return type(value).__name__


def trace(test):
    frames = []
    watch = {"_get_delta", "_get_step", "_indicators", "_sym_solve", "_ip_hsd"}

    def profile(frame, event, result):
        code = frame.f_code
        if (
            event == "return"
            and code.co_name in watch
            and code.co_filename.endswith("_linprog_ip.py")
        ):
            data = {key: serial(x) for key, x in frame.f_locals.items()}
            frames.append([code.co_name, data, serial(result)])

    previous = sys.getprofile()
    try:
        sys.setprofile(profile)
        test().test_bug_6690()
    except AssertionError as exc:
        outcome = str(exc)
    else:
        outcome = "passed"
    finally:
        sys.setprofile(previous)
    print(test.__name__, outcome, len(frames), "events")
    return {"outcome": outcome, "frames": frames}


def dot_order(n):
    """Identify the addition order and fused pairs of a contiguous dot."""
    a = np.zeros(n)
    b = np.ones(n)
    groups = set()
    fused = []
    for i in range(n):
        for j in range(i + 1, n):
            a[i], a[j] = 2**60, -(2**60)
            # A unit contribution survives only when the two larger
            # operands cancel before they are added to it.
            group = {i, j}
            for k in range(n):
                if k in (i, j):
                    continue
                a[k] = 1
                if a.dot(b) == 0:
                    group.add(k)
                a[k] = 0
            groups.add(tuple(sorted(group)))
            a[i] = a[j] = 0
        a[i] = -1
        for j in range(n):
            if j == i:
                continue
            a[j], b[j] = 1 + 2**-27, 1 - 2**-27
            if a.dot(b) != 0:
                fused.append((i, j))
            a[j], b[j] = 0, 1
        a[i] = 0
    return {"groups": sorted(groups), "fused": fused}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", action="store_true")
    opts = parser.parse_args()
    if hasattr(np, "__rustynumpy_version__") != opts.port:
        raise RuntimeError(f"wrong implementation at {np.__file__}")
    trials = [TestLinprogIPSparse, TestLinprogIPSparsePresolve]
    report = {test.__name__: trace(test) for test in trials}
    # Distinguish processors with the same platform string but different
    # BLAS implementations. Exercise lengths around vector boundaries.
    rng = random.Random(123)
    products = []
    for length in range(1, 66):
        a, b = (np.array([rng.uniform(-1, 1) for _ in range(length)]) for _ in range(2))
        products.append(float(a.dot(b)).hex())
    report.update(
        platform=platform.platform(),
        scipy=scipy.__version__,
        numpy=np.__version__,
        pools=threadpool_info(),
        products=products,
        order={n: dot_order(n) for n in (10, 16, 32)},
    )
    print("Contiguous double dots", hashlib.sha256(repr(products).encode()).hexdigest())
    opts.output.parent.mkdir(parents=True, exist_ok=True)
    opts.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
