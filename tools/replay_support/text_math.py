"""Replay Python text primitives and NumPy's private complex kernels."""

import base64

import numpy as np
from numpy._rust import _replay as rust


def bind_text(golden):
    # The port delegates Python formatting and Python constructors to CPython.
    # The generator uses the same builtins. Exercise the actual Rust parser
    # for NumPyOS_ascii_strtod instead of the Python facsimile in this driver.
    write = golden.write_records

    def run(crate, topic, records):
        def evaluate():
            for row in records:
                if "strtod" in row:
                    pairs = [
                        rust.ascii_strtod(base64.b64decode(b.split(":")[1]))
                        for b in row["strtod"]
                    ]
                    row["r"] = golden.raw([v for v, _ in pairs], "f8")
                    row["n"] = [n for _, n in pairs]
                yield row

        write(crate, topic, evaluate())

    golden.write_records = run


def run_fallback(golden):
    import gen_cmath_fallback as driver

    def call(library, name, x, y=None):
        if y is None:
            y = x
        out, flags = rust.complex_fallback(
            name, x.dtype == np.complex64, x.tobytes(), y.tobytes()
        )
        return driver.gen_math.quiet(np.frombuffer(out, x.dtype).copy()), np.frombuffer(
            flags, np.uint8
        )

    driver.call = call
    for dtype, n in ((np.complex64, 1500), (np.complex128, 900)):
        topic = "cmath_fallback_c" + str(np.dtype(dtype).itemsize)
        golden.write_records("math", topic, driver.records(None, dtype, n))
