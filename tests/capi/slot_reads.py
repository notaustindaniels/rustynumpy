"""Measure which NumPy 2.5.3 function slots the native test consumer reads.

Run once with each package on the import path. This is a separate diagnostic.
The normal layout test compiles without the counters. No table or installed
header is modified.
"""

import argparse
import csv
import ctypes
import re
import shlex
import subprocess
import sysconfig
import tempfile
from pathlib import Path

import layout
import numpy as np

TABLES = [("Array", "multiarray", 259), ("UFunc", "ufunc", 43)]
COUNTER = """
static unsigned reads[2][379];
static inline void *read_slot(void **table, int code, int index) {
    ++reads[code][index];
    return table[index];
}
unsigned read_count(int code, int index) { return reads[code][index]; }
"""


def declarations(table, header, count):
    source = Path(np.get_include(), "numpy", f"__{header}_api.h").read_text()
    lines = source.replace("\\\n", " ")
    functions = re.findall(
        rf"^#define (\w+) .*\(\*\).*Py{table}_API\[(\d+)\]", lines, re.MULTILINE
    )
    assert len(functions) == count == len({index for _, index in functions})
    return [(int(index), name) for name, index in functions]


def instrument(match):
    table, index = match.groups()
    code = int(table == "PyUFunc_API")
    return f"read_slot({table}, {code}, {index})"


def run(output):
    assert np.__version__ == "2.5.3"
    mode = "port" if hasattr(np, "__rustynumpy_version__") else "reference"
    compiler = shlex.split(sysconfig.get_config_var("CC"))
    linker = shlex.split(sysconfig.get_config_var("LDSHARED"))
    with tempfile.TemporaryDirectory() as work:
        # Expand first, so that the macros and inline functions are counted
        # just like explicit table accesses in the consumer.
        source = subprocess.check_output(
            [
                *compiler,
                "-E",
                "-I" + np.get_include(),
                "-I" + sysconfig.get_path("include"),
                Path(__file__).with_name("layout.c"),
            ],
            text=True,
        )
        path = Path(work) / "instrumented.i"
        library = str(Path(work) / "probe.so")
        path.write_text(
            COUNTER + re.sub(r"(PyArray_API|PyUFunc_API)\[(\d+)\]", instrument, source)
        )
        subprocess.run([*linker, "-fPIC", path, "-o", library], check=True)
        probe = ctypes.PyDLL(library)
        probe.read_count.argtypes = [ctypes.c_int, ctypes.c_int]
        probe.read_count.restype = ctypes.c_uint
        layout.check(library, mode)
        rows = []
        for code, (table, header, count) in enumerate(TABLES):
            names = declarations(table, header, count)
            for index, name in names:
                rows.append((table, index, name, probe.read_count(code, index)))
            reached = sum(row[3] > 0 for row in rows if row[0] == table)
            print(f"{mode} {table} API reached {reached} of {count} function slots")

    if output:
        with output.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["Table", "Index", "Function", "Reads"])
            writer.writerows(rows)
    missing = [name for _, _, name, count in rows if not count]
    if missing:
        raise SystemExit(
            "Function slots not reached by the probe\n" + "\n".join(missing)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    run(parser.parse_args().output)
