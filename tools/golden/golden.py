"""Helpers shared by the golden-file generators.

Import this module before numpy: it switches NumPy to its portable code paths, so
that the recorded results do not depend on the CPU of the machine that ran the
generator (NumPy uses less accurate SIMD versions of many functions when the CPU
has AVX2 or AVX-512).

Run a generator from anywhere with an interpreter that has numpy==2.5.3:

    python tools/golden/gen_<topic>.py
"""

import base64
import gzip
import io
import json
import os
import pathlib

os.environ.setdefault("NPY_DISABLE_CPU_FEATURES", "X86_V3 X86_V4 AVX512_ICL AVX512_SPR")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

if np.__version__ != "2.5.3":
    raise SystemExit(f"golden files must be generated with numpy 2.5.3, not {np.__version__}")

ROOT = pathlib.Path(__file__).resolve().parents[2]


# --- raw records: for kernels, which know nothing about arrays ----------------


def raw(values, dtype=None):
    """Encode numbers bit-exactly as "<code>:<base64 of the little-endian bytes>".

    `code` is a NumPy type string without byte order (f8, i4, c16, b1, ...).
    Read it in Rust with `testkit::raw::vec::<f64>(&record["x"])`.
    """
    a = np.ascontiguousarray(values, dtype=dtype).ravel()
    a = a.astype(a.dtype.newbyteorder("<"), copy=False)
    return f"{a.dtype.kind}{a.dtype.itemsize}:{base64.b64encode(a.tobytes()).decode()}"


def raw_bytes(data):
    """Encode a bytes object; read it with `testkit::raw::bytes`."""
    return "b:" + base64.b64encode(bytes(data)).decode()


def path(crate, topic):
    """Path of the golden file `topic` of `crates/<crate>`."""
    return ROOT / "crates" / crate / "tests" / "golden" / f"{topic}.jsonl.gz"


def write_records(crate, topic, records):
    """Write JSON-serialisable dicts, one per line. The output is reproducible."""
    target = path(crate, topic)
    target.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    count = 0
    with gzip.GzipFile(fileobj=buffer, mode="wb", compresslevel=9, mtime=0, filename="") as f:
        for record in records:
            f.write(json.dumps(record, separators=(",", ":"), allow_nan=False).encode() + b"\n")
            count += 1
    target.write_bytes(buffer.getvalue())
    print(f"{target.relative_to(ROOT)}: {count} records, {len(buffer.getvalue()) / 1024:.0f} KiB")
