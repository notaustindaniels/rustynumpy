"""Compare C-level resize reference checks against the installed NumPy wheel.

Run with a directory that contains the port built as numpy. Compile the
same client against both header sets and run each in fresh interpreters.
"""

import ctypes
import json
import sys

import numpy as np
from header_pairs import compare_headers


def exercise(binary, implementation):
    assert hasattr(np, "__rustynumpy_version__") == (implementation == "port")
    resize = ctypes.PyDLL(binary).resize_with_owners
    resize.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_ssize_t]
    resize.restype = ctypes.py_object
    cases = {}
    for count in (1, 2, 3):
        for check in (True, False):
            for size in (1, 2, 5, 0):
                key = f"owners={count} check={check} size={size}"
                try:
                    a = resize(count, check, size)
                except ValueError as error:
                    cases[key] = str(error)
                else:
                    assert a.tolist() == [7, -3, 0, 0, 0][:size]
                    assert a.base is None and a.flags.owndata
                    cases[key] = a.tolist()
    print(json.dumps(cases, sort_keys=True))


def main(directory):
    results = compare_headers(__file__, directory)
    expected = results[0]
    assert len(expected) == 24
    assert expected["owners=1 check=True size=5"] == [7, -3, 0, 0, 0]
    assert "cannot resize" in expected["owners=3 check=True size=5"]
    for actual in results[1:]:
        assert actual == expected, {
            k: (expected[k], actual[k]) for k in expected if actual[k] != expected[k]
        }
    print("C resize checks agreed on all 24 cases with both sets of headers")


if __name__ == "__main__":
    if sys.argv[1] == "--exercise":
        exercise(sys.argv[2], sys.argv[3])
    else:
        main(sys.argv[1])
