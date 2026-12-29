"""Compare C-level resize reference checks against the installed NumPy wheel.

Run with a directory that contains the port built as numpy. Compile the
same client against both header sets and run each in fresh interpreters.
"""

import ctypes
import json
import os
import shlex
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

import numpy as np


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
    assert not hasattr(np, "__rustynumpy_version__")
    site = Path(directory).resolve()
    assert (site / "numpy" / "__init__.py").is_file()
    runtime = {
        "reference": dict(os.environ),
        "port": {**os.environ, "PYTHONPATH": str(site)},
    }
    includes = (Path(np.get_include()), site / "numpy" / "_core" / "include")
    compiler = shlex.split(sysconfig.get_config_var("LDSHARED"))
    script = Path(__file__).resolve()
    results = []
    with tempfile.TemporaryDirectory() as work:
        for index, include in enumerate(includes):
            binary = str(Path(work) / f"resize{index}.so")
            subprocess.run(
                [
                    *compiler,
                    "-fPIC",
                    "-I" + str(include),
                    "-I" + sysconfig.get_path("include"),
                    script.with_suffix(".c"),
                    "-o",
                    binary,
                ],
                check=True,
            )
            for name, env in runtime.items():
                report = subprocess.check_output(
                    [sys.executable, script, "--exercise", binary, name],
                    env=env,
                    cwd=work,
                )
                results.append(json.loads(report))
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
