"""Compare C type numbers, letter aliases, item sizes and null inputs."""

import ctypes
import json
import sys

import numpy as np
from header_pairs import compare_headers


def summary(call, *args):
    try:
        obj = call(*args)
    except (ValueError, TypeError, RuntimeError, SystemError) as exc:
        return [type(exc).__name__, str(exc)]
    if obj is None or isinstance(obj, int):
        return obj
    if isinstance(obj, type):
        return obj.__name__
    dt = obj if isinstance(obj, np.dtype) else obj.dtype
    fields = [dt.num, dt.type.__name__, dt.char, dt.itemsize, dt.str]
    if isinstance(obj, np.ndarray):
        fields.extend([obj.shape, obj.strides, obj.flags.owndata])
    return fields


def exercise(binary, implementation):
    assert hasattr(np, "__rustynumpy_version__") == (implementation == "port")
    probe = ctypes.PyDLL(binary)
    call = probe.construct
    call.argtypes = [ctypes.c_int] * 3
    call.restype = ctypes.py_object
    null = probe.null_input
    null.argtypes = [ctypes.c_int, ctypes.py_object]
    null.restype = ctypes.py_object
    cases = {}
    codes = [*range(24), np.dtype("T").num]
    letters = "?bBhHiIlLqQnNpPefdgFDGOSUcVMmT"
    for code in [*codes, *map(ord, letters), -1, 25, 26]:
        for slot in (45, 46, 91, 93, 95, 96):
            if slot == 91 and code in (-1, 25, 26):
                continue
            for width in ((-1, 0, 4, 12) if slot == 93 else (0,)):
                key = f"slot={slot} code={code} width={width}"
                cases[key] = summary(call, slot, code, width)
    for which in range(9):
        cases[f"null {which}"] = summary(null, which, np.ones(2))
    print(json.dumps(cases, sort_keys=True))


def main(directory):
    results = compare_headers(__file__, directory)
    expected = results[0]
    assert len(expected) > 500
    for actual in results[1:]:
        changes = {
            k: (expected[k], actual[k]) for k in expected if actual[k] != expected[k]
        }
        if changes:
            for k, values in changes.items():
                print(k, *values)
            raise AssertionError(f"{len(changes)} different C constructor outcomes")
    print("C constructor checks agreed with both sets of headers", len(expected))


if __name__ == "__main__":
    if sys.argv[1] == "--exercise":
        exercise(sys.argv[2], sys.argv[3])
    else:
        main(sys.argv[1])
