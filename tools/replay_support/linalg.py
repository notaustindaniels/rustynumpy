"""Private ILP64 driver adapter. No linked OpenBLAS or second NumPy."""

import ast
import base64
import ctypes
import itertools
import math
import random
import runpy
import struct

import numpy as np
from numpy._rust import _replay as rust

TYPES = {"s": np.float32, "d": np.float64, "c": np.complex64, "z": np.complex128}
REAL = {"s": np.float32, "d": np.float64, "c": np.float32, "z": np.float64}


def encode(value):
    if isinstance(value, np.ndarray):
        if not (value.flags.f_contiguous or value.flags.c_contiguous):
            raise ValueError("expected a contiguous array")
        if value.dtype.hasobject or value.dtype.char == "T":
            raise TypeError("array with pointers passed to kernel")
        return value.tobytes(order="A")
    if isinstance(value, str):
        return value.encode("ascii")
    return struct.pack("=q", int(value))


def routine(name):
    if name.startswith("i") and name.endswith("amax"):
        return name[1], "iamax"
    if name in ("scasum", "dzasum"):
        return name[1], "asum"
    if name in ("csscal", "zdscal"):
        return name[0], "scal_real"
    if name in ("csrot", "zdrot", "srot", "drot"):
        return name[0], "rot_real"
    if name.startswith("ila"):
        return name[3], "ila" + name[4:]
    return name[0], name[1:]


def call(name, *args, result=None):
    kind, op = routine(name)
    inputs = [encode(x) for x in args]
    value, modified = rust.linear_algebra(ord(kind), op, inputs)
    for arg, before, after in zip(args, inputs, modified, strict=True):
        if before == after:
            continue
        if not isinstance(arg, np.ndarray) or len(after) != arg.nbytes:
            raise ValueError(f"inconsistent writeback in {name}")
        arg.ravel("K").view(np.uint8)[:] = np.frombuffer(after, np.uint8)
    return (
        result(value if result != ctypes.c_int64 else int(value)).value
        if result
        else None
    )


def function(name, *args):
    kind = ctypes.c_float if name[0] in "sc" else ctypes.c_double
    return call(name, *args, result=kind)


def ilaenv(spec, name, n):
    value, _ = rust.linear_algebra(
        ord(name[0].lower()), "ilaenv", [encode(v) for v in (spec, name, n)]
    )
    return int(value)


def run_rounding(path, golden):
    # The original worker reloads the module and initialises the same
    # random seed per OpenBLAS core. Here each level selects a Rust kernel.
    module = runpy.run_path(str(path))
    records = [*module["not_finite"](), *module["squares"]()]
    for number, level in enumerate(module["CORES"], 1):
        actual = rust.simd_level(number)
        worker = runpy.run_path(str(path))
        for record in worker["factors"](level):
            if actual != number:
                record["available_simd"] = actual
            records.append(record)
    golden.write_records("linalg", "lapack_rounding", records)


def integers(n):
    return np.zeros(n, np.int64)


class ComplexDots:
    """The BLAS driver uses the CBLAS output-parameter ABI for complex dot."""

    def __getattr__(self, name):
        routine = name.removeprefix("scipy_cblas_").removesuffix("_sub64_")
        if routine not in ("cdotu", "cdotc", "zdotu", "zdotc"):
            raise AttributeError(name)

        def apply(n, x, sx, y, sy, output):
            call(routine, n.value, x, sx.value, y, sy.value, output)

        return apply


def run_blas(path, golden):
    # The original module opens a private wheel .so at import time. Load
    # exactly its two generators and size constants instead. Nothing in
    # the matrix generation, options or calls is changed.
    driver = ast.parse(path.read_text(), str(path))
    functions = {"records", "special_records"}
    body = [
        node
        for node in driver.body
        if (isinstance(node, ast.FunctionDef) and node.name in functions)
        or (
            isinstance(node, ast.Assign)
            and ast.unparse(node.targets[0]) == "(M, N, K, LD)"
        )
    ]
    if len(body) != 3:
        raise ValueError("unexpected BLAS driver")
    scope = {
        "ctypes": ctypes,
        "itertools": itertools,
        "math": math,
        "random": random,
        "np": np,
        "TYPES": TYPES,
        "call": call,
        "arg": lambda a: a,
        "blas": ComplexDots(),
        "golden": golden,
    }
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), scope)  # noqa: S102 - pinned driver verified before loading

    def records():
        for row in itertools.chain(scope["records"](), scope["special_records"]()):
            if row["op"] == "nrm2":
                # The old driver uses Python's math.hypot as an oracle.
                # Apply the Rust norm kernel to the same selected vectors.
                x = np.frombuffer(base64.b64decode(row["x"].split(":")[1]), row["type"])
                value = function("snrm2" if x.itemsize == 4 else "dnrm2", x.size, x, 1)
                row["out"] = golden.raw([value], x.dtype)
            yield row

    golden.write_records("math", "blas", records())
