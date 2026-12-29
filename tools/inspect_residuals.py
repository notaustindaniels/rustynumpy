"""Calculate reconstruction and backward errors for the largest replay discrepancies.

Input is the JSON written by the verified replay comparison, never executable
code. Evaluate both sets of answers on the same original inputs. Preserve
the exact byte verdict, including differences between valid decompositions.
"""

import base64
import csv
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(os.environ["RUNNER_TEMP"]) / "evidence" / "replay"


def array(record, value):
    obj = value["a"]
    code = obj["d"]
    assert code.lstrip(">") in tuple("?bBhHiIlLqQefdFD")
    dtype = np.dtype(code)
    assert dtype.kind in "biufc"
    if "buf" in obj:
        buf = record["bufs"][obj["buf"]]["x"]
        offset, strides = obj.get("off", 0), obj.get("st")
    else:
        # Results store C-order copies, irrespective of their original strides.
        buf = obj["x"]
        offset, strides = 0, None
    raw = base64.b64decode(buf, validate=True)
    shape = obj.get("sh", ())
    assert math.prod(shape) <= 10_000_000 and len(shape) <= 32
    data = np.ndarray(shape, dtype=dtype, buffer=raw, offset=offset, strides=strides)
    assert not data.flags.writeable
    return data.astype(np.clongdouble if dtype.kind == "c" else np.longdouble)


def adjoint(x):
    return x.conj().swapaxes(-2, -1)


def inf_norm(x):
    """Induced infinity norm for each matrix in the batch."""
    return np.max(np.sum(np.abs(x), axis=-1), axis=-1, initial=0)


def ratio(error, size):
    div = np.where(size == 0, 1, size)
    return float(np.max(inf_norm(error) / div, initial=0))


def hermitian(a, uplo):
    triangle = np.tril(a, -1) if uplo == "L" else np.triu(a, 1)
    diagonal = np.eye(a.shape[-1]) * np.diagonal(a, axis1=-2, axis2=-1).real[..., None, :]
    return triangle + adjoint(triangle) + diagonal


def metrics(record, original):
    op, args = original["op"], original["args"]
    if op == "gufunc":
        op, *args = args
    kw = original.get("kw", {})
    a = array(original, args[0])
    ok = record["ok"]
    if op in ("inv", "solve"):
        x = array(record, ok)
        if op == "solve":
            b = array(original, args[1])
            if b.ndim == 1:
                x, b = x[..., None], b[..., None]
        else:
            b = np.eye(a.shape[-1], dtype=a.dtype)
        return op, ratio(a @ x - b, inf_norm(a) * inf_norm(x) + inf_norm(b)), None
    if op in ("svd", "svd_f", "svd_s"):
        u, s, vh = [array(record, x) for x in ok["t"]]
        if kw.get("hermitian", False):
            a = hermitian(a, "L")
        k = s.shape[-1]
        restored = (u[..., :, :k] * s[..., None, :]) @ vh[..., :k, :]
        left = adjoint(u) @ u - np.eye(u.shape[-1])
        right = vh @ adjoint(vh) - np.eye(vh.shape[-2])
        ortho = max(np.max(inf_norm(left)), np.max(inf_norm(right)))
        return "svd", ratio(restored - a, inf_norm(a)), float(ortho)
    if op in ("eig", "eigh"):
        eigenvalues, v = [array(record, x) for x in ok["t"]]
        if op == "eigh":
            uplo = kw.get("UPLO", args[1] if len(args) > 1 else "L").upper()
            assert uplo in ("L", "U")
            a = hermitian(a, uplo)
        result = v * eigenvalues[..., None, :]
        denominator = inf_norm(a) * inf_norm(v) + inf_norm(result)
        orthogonality = None
        if op == "eigh":
            orthogonality = float(np.max(inf_norm(adjoint(v) @ v - np.eye(v.shape[-1]))))
        return op, ratio(a @ v - result, denominator), orthogonality
    if op == "pinv":
        x = array(record, ok)
        denominator = inf_norm(a) ** 2 * inf_norm(x) + inf_norm(a)
        return op, ratio(a @ x @ a - a, denominator), None
    if op == "eigvals":
        w = array(record, ok)
        # Scale by the norm of A before evaluating each characteristic
        # determinant with ordinary partial pivoting in extended precision.
        worst = 0
        for matrix, eig in zip(a.reshape(-1, *a.shape[-2:]), w.reshape(-1, w.shape[-1]), strict=True):
            for value in eig:
                step = max(inf_norm(matrix), abs(value), 1)
                m = (matrix - np.eye(len(matrix)) * value) / step
                for col in range(len(matrix) - 1):
                    row = col + int(np.argmax(np.abs(m[col:, col])))
                    m[[col, row]] = m[[row, col]]
                    if m[col, col] != 0:
                        m[col + 1:] -= m[col + 1:, col, None] * (m[col] / m[col, col])
                worst = max(worst, abs(np.prod(np.diagonal(m))))
        return op, float(worst), None
    raise ValueError(op)


def main():
    assert np.__version__ == "2.5.3" and not hasattr(np, "__rustynumpy_version__")
    assert np.finfo(np.longdouble).nmant > 52
    examples = [json.loads(line) for line in (ROOT / "port-inspection.jsonl").read_bytes().splitlines()]
    rows, stats = [], defaultdict(list)
    for row in examples:
        expected, actual = row["expected"], row["observed"]
        op = expected["op"]
        topic, index = row["topic"], row["row"]
        if topic.startswith("core/") and "nonfinite" in row["kinds"]:
            print("Complex case", topic, index, op, [array(expected, arg).tolist() for arg in expected["args"]],
                  array(expected, expected["ok"]).tolist(), array(actual, actual["ok"]).tolist(),
                  expected.get("warn"), actual.get("warn"))
        if not topic.startswith("linalg/") or "err" in expected or "err" in actual:
            continue
        method = expected["args"][0] if op == "gufunc" else op
        if method not in ("inv", "solve", "pinv", "eig", "eigvals", "eigh", "svd", "svd_f", "svd_s"):
            continue
        a, b = (metrics(obj, expected) for obj in (expected, actual))
        assert a[0] == b[0]
        raw = expected["args"][int(op == "gufunc")]["a"]
        dtype = raw["d"]
        args = [topic, index, method, dtype, raw.get("sh", []), a[1], b[1], a[2], b[2]]
        rows.append(args)
        assert all(math.isfinite(x) for x in args[5:] if x is not None)
        stats[a[0], dtype].append(args)
    for key, records in sorted(stats.items()):
        numbers = [max((v[i] or 0) for v in records) for i in range(5, 9)]
        print("Residuals", key, len(records), *(f"{v:.6g}" for v in numbers))
    print("Matrix checks", len(rows))
    with (ROOT / "residuals.tsv").open("w") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(["Topic", "Index", "Operation", "Dtype", "Shape", "Original residual", "Port residual",
                         "Original orthogonality", "Port orthogonality"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
