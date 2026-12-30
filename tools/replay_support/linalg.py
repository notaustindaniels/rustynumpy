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
    if name == "iparmq":
        return "d", name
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


def decode(encoded):
    dtype, raw = encoded.split(":", 1)
    if dtype not in ("f4", "f8", "c8", "c16"):
        raise ValueError(dtype)
    return np.frombuffer(base64.b64decode(raw, validate=True), "<" + dtype).copy()


def multishift(path, golden):
    """Use the recorded shifts, seeds, scales and sparse test inputs.

    The generator searches for matrices by perturbing hundreds of provisional
    examples. That search selects different matrices after a rounding change.
    We already have the particular seeds chosen in the original recording.
    """
    import gzip
    import json

    module = runpy.run_path(str(path))
    seeded, hessenberg, col = module["seeded"], module["hessenberg"], module["col"]
    raw = golden.raw

    def cases():
        with gzip.open(golden.path("linalg", "lapack_multishift")) as stream:
            yield from map(json.loads, stream)

    def replay(r):
        op, p, n = r["op"], r["type"], r["n"]
        dt = TYPES[p]
        result = {"op": op, "type": p, "n": n}
        if op == "order":
            routine, seed, kind = r["routine"], r["seed"], r["kind"]
            a = seeded(p, seed, n, kind)
            if routine != "geev":
                a = hessenberg(a)
            values = module["eigenvalues"](p, routine, a)
            result.update(routine=routine, seed=seed, kind=kind, w=raw(values))
        elif op == "laqr5":
            lo, hi = r["ktop"], r["kbot"]
            h = hessenberg(seeded(p, n, n, "plain"))
            for i in (lo, hi):
                if 0 < i < n:
                    h[i, i - 1] = 0
            s = decode(r["s"])
            ns = len(s)
            shifts = [s.copy()] if p in "cz" else [s.real.copy(), s.imag.copy()]
            z = np.eye(n, dtype=dt, order="F")
            v, u, wv, wh = [
                np.zeros(k, dt) for k in (3 * ns, 4 * ns * ns, 2 * n * ns, 2 * n * ns)
            ]
            call(
                p + "laqr5",
                int(r["wantt"]),
                1,
                2,
                n,
                lo + 1,
                hi,
                ns,
                *shifts,
                h,
                n,
                1,
                n,
                z,
                n,
                v,
                3,
                u,
                2 * ns,
                n,
                wv,
                n,
                n,
                wh,
                2 * ns,
            )
            result.update(
                wantt=r["wantt"], ktop=lo, kbot=hi, s=raw(s), h=col(h), z=col(z)
            )
        elif op == "laqr3":
            kind, nw = r["kind"], r["nw"]
            h = hessenberg(seeded(p, n, n, kind))
            z = np.eye(n, dtype=dt, order="F")
            ns, nd = integers(1), integers(1)
            parts = module["eigenvalue_arrays"](p, n)
            work = np.zeros(80 * n, dt)
            call(
                p + "laqr3",
                1,
                1,
                n,
                1,
                n,
                nw,
                h,
                n,
                1,
                n,
                z,
                n,
                ns,
                nd,
                *parts,
                np.zeros(nw * nw, dt),
                nw,
                n,
                np.zeros(nw * n, dt),
                nw,
                n,
                np.zeros(nw * n, dt),
                n,
                work,
                len(work),
            )
            result.update(kind=kind, nw=nw, shifts=int(ns[0]), deflated=int(nd[0]))
        elif op == "sparse":
            inputs = decode(r["h"]).reshape(-1, n, n)
            forms, vectors = [], []
            for original in inputs:
                h = original.T.copy("F")
                z, w, info = (
                    np.eye(n, dtype=dt, order="F"),
                    np.zeros(n, dt),
                    integers(1),
                )
                call(p + "lahqr", 1, 1, n, 1, n, h, n, w, 1, n, z, n, info)
                if info[0]:
                    raise ValueError(f"LAHQR failed with info={info[0]}")
                forms.append(np.triu(h).T)
                vectors.append(z.T.copy())
            result.update(
                h=raw(inputs), t=raw(np.array(forms)), z=raw(np.array(vectors))
            )
        elif op == "scal":
            x, alpha = decode(r["x"]), decode(r["alpha"])
            y = x.copy()
            call(p + "scal", n, alpha, y, r["inc"])
            result.update(inc=r["inc"], alpha=raw(alpha), x=raw(x), y=raw(y))
        else:
            raise ValueError(op)
        return result

    golden.write_records("linalg", "lapack_multishift", (replay(r) for r in cases()))
