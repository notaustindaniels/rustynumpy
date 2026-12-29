"""Inspect individual complex fallback elements behind the pinned block digests."""

import base64
import csv
import gzip
import json
from collections import Counter
from pathlib import Path
import sys
import tempfile

CODE = Path("code").resolve()
GOLDEN = CODE / "build/golden/fb1ebaea404eac9e1474e0f8cf68f85e3011c38b"
TARGET = Path("checks")
mode = sys.argv[1]
sys.path.insert(0, str(GOLDEN / "tools/golden"))
if mode == "port":
    sys.path.insert(0, str(CODE / "build/port"))

import golden
import gen_cmath_fallback as driver
import gen_math
import numpy as np

assert np.__version__ == "2.5.3" and hasattr(np, "__rustynumpy_version__") == (mode == "port")
print(mode, np.__file__)


def captured(library, dt, n):
    # Observe returned vectors alongside the unmodified generator's own CRCs.
    full = []

    def observe(frame, event, result):
        if event != "return" or frame.f_code is not driver.call.__code__ or result is None:
            return
        args = frame.f_locals
        x, y = args["x"], args["y"]
        out, flags = result
        full.append(dict(x=golden.raw(x), y=golden.raw(y), out=golden.raw(out),
                         flags=golden.raw(flags), op=args["name"]))

    path = golden.path("math", "cmath_fallback_c" + str(np.dtype(dt).itemsize))
    with gzip.open(path) as inp:
        original = list(map(json.loads, inp))
    sys.setprofile(observe)
    try:
        recorded = list(driver.records(library, dt, n))
    finally:
        sys.setprofile(None)
    assert original == recorded and len(full) == len(recorded) - 1
    for data, desc in zip(full, original[1:], strict=True):
        assert data["op"] == desc["op"]
        yield dict(data, header=desc)


def unpack(s):
    dt, payload = s.split(":")
    return np.frombuffer(base64.b64decode(payload, validate=True), dtype=dt)


def generate():
    with tempfile.TemporaryDirectory() as temp, gzip.open("reference.gz", "wt") as stream:
        lib = driver.build(Path(temp))
        for dt, n in ((np.complex64, 1500), (np.complex128, 900)):
            for row in captured(lib, dt, n):
                stream.write(json.dumps(row) + "\n")


def port():
    from numpy._rust import _replay

    with gzip.open("reference.gz") as ref, gzip.open("replaced.gz", "wt") as stream:
        for row in map(json.loads, ref):
            x, y = [unpack(row[k]) for k in ("x", "y")]
            data, raised = _replay.complex_fallback(
                row["op"], x.dtype == np.complex64, x.tobytes(), y.tobytes()
            )
            out = gen_math.quiet(np.frombuffer(data, x.dtype).copy())
            flags = np.frombuffer(raised, dtype=np.uint8)
            assert out.size == flags.size == x.size
            stream.write(json.dumps(dict(out=golden.raw(out), flags=golden.raw(flags))) + "\n")


def compare():
    TARGET.mkdir(exist_ok=True)
    fields = ["type", "op", "group", "elements", "value_diffs", "different_flags",
              "finite_components", "max_scaled", "zero_sign", "nonfinite"]
    totals = Counter()
    examples = {}
    checks = 0
    with gzip.open("reference.gz") as a, gzip.open("replaced.gz") as b, (TARGET / "vector.tsv").open("w") as out:
        table = csv.writer(out, delimiter="\t", lineterminator="\n")
        table.writerow(fields)
        for left, right in zip(map(json.loads, a), map(json.loads, b), strict=True):
            h = left["header"]
            x, y = unpack(left["x"]), unpack(left["y"])
            first, second = [unpack(r["out"]) for r in (left, right)]
            old, new = [unpack(r["flags"]) for r in (left, right)]
            assert gen_math.digest(first) == h["crc"] and gen_math.digest(old) == h["flags"]
            assert first.dtype == second.dtype and first.shape == second.shape == old.shape == new.shape
            checks += len(first)
            values = first.view(first.real.dtype)
            other = second.view(second.real.dtype)
            uint = np.uint32 if values.itemsize == 4 else np.uint64
            changed = values.view(uint) != other.view(uint)
            finite = changed & np.isfinite(values) & np.isfinite(other)
            zeros = finite & (values == 0) & (other == 0)
            finite &= ~zeros
            exceptional = changed & ~(finite | zeros)
            l = values[finite].astype(np.longdouble)
            r = other[finite].astype(np.longdouble)
            scaled = np.abs(l-r) / np.maximum(1, np.maximum(np.abs(l), np.abs(r)))
            largest = float(np.max(scaled, initial=0))
            ndiff = int(changed.reshape(-1, 2).any(axis=1).sum())
            flags = int(np.sum(old != new))
            assert bool(ndiff) == (gen_math.digest(second) != h["crc"])
            assert bool(flags) == (gen_math.digest(new) != h["flags"])
            summary = [h["t"], h["op"], h["kind"], len(first), ndiff, flags,
                       int(finite.sum()), largest, int(zeros.sum()), int(exceptional.sum())]
            table.writerow(summary)
            if ndiff or flags:
                totals["different_records"] += 1
                totals["different_values"] += ndiff
                totals["different_flags"] += flags
                totals["zero_sign"] += int(zeros.sum())
                totals["nonfinite"] += int(exceptional.sum())
                totals["finite_components"] += int(finite.sum())
                totals["large_finite"] += int(np.sum(scaled > 1e-5))
                print("Changed", *summary)
                selected = np.flatnonzero(exceptional.reshape(-1, 2).any(axis=1) | (old != new))
                if largest:
                    selected = np.append(selected, np.flatnonzero(finite)[np.argmax(scaled)] // 2)
                if len(selected):
                    key = "/".join(summary[:3])
                    samples = []
                    for i in np.unique(selected):
                        samples.append([int(i), *[repr(complex(v[i])) for v in (x, y, first, second)],
                                        int(old[i]), int(new[i])])
                    examples[key] = samples
                    if largest > 1e-5 or exceptional.any():
                        print("Large or nonfinite", key, samples[:3])
    (TARGET / "cases.json").write_text(json.dumps(examples, indent=1))
    print("Total elements", checks, dict(totals))
    (TARGET / "summary.json").write_text(json.dumps(dict(totals, elements=checks), indent=2))


{"wheel": generate, "port": port, "compare": compare}[mode]()
