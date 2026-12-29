"""Compile one native caller against both public include trees on Unix."""

import json
import os
import shlex
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

import numpy as np


def compare_headers(source, directory):
    """Run the same .c file and Python driver in all four combinations.

    Each test has a companion source file of the same name. Pass the
    directory containing the port built as numpy. Return the wheel's
    own report first, then the other three reports.
    """
    assert not hasattr(np, "__rustynumpy_version__")
    site = Path(directory).resolve()
    assert (site / "numpy" / "__init__.py").is_file()
    runtime = {
        "reference": dict(os.environ),
        "port": {**os.environ, "PYTHONPATH": str(site)},
    }
    includes = (Path(np.get_include()), site / "numpy" / "_core" / "include")
    compiler = shlex.split(sysconfig.get_config_var("LDSHARED"))
    script = Path(source).resolve()
    results = []
    with tempfile.TemporaryDirectory() as work:
        for index, include in enumerate(includes):
            binary = str(Path(work) / f"probe{index}.so")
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
    return results
