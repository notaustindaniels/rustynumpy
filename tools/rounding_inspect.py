"""Retest private getrf and potrf on the exact recorded input matrices."""

import base64
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import sys


CODE = Path("code").resolve()
BRANCH = CODE / "build/golden/fb1ebaea404eac9e1474e0f8cf68f85e3011c38b"
PATH = BRANCH / "crates/linalg/tests/golden/lapack_rounding.jsonl.gz"
MODE = sys.argv[1]
FILES = Path("checks")


def select(rows):
    return {i: r for i, r in enumerate(map(json.loads, rows)) if r.get("op") in ("getrf", "potrf")}


def previous():
    from verify_results import api, fetch

    run = api("runs/52437221015")
    assert run["head_sha"] == "0572c3d04c32fda1ba88184986fcd350b09fd7d7"
    assert run["path"] == ".github/workflows/replay.yml" and run["run_attempt"] == 1
    desc = dict(head_sha=run["head_sha"], archives={})
    artifacts = api("runs/52437221015/artifacts")["artifacts"]
    FILES.mkdir(exist_ok=True)
    for label in ("replay", "reference-replay"):
        with fetch(desc, artifacts, label) as z:
            source = gzip.decompress(z.read("records/linalg.lapack_rounding.jsonl.gz"))
        (FILES / (label + ".jsonl")).write_bytes(source)
    (FILES / "sources.json").write_text(json.dumps(desc, indent=2))


def decode(row):
    word, raw = row["a"].split(":")
    dt = np.dtype(word)
    assert dt.kind in "fc"
    n = row["n"]
    return np.frombuffer(base64.b64decode(raw, validate=True), dt).reshape(n, n).T


def evaluate(records):
    import replay_support.linalg as lapack

    assert hasattr(np, "__rustynumpy_version__")
    levels = {"base": 1, "v3": 2, "v4": 3}
    active = None
    with (FILES / "fixed.jsonl").open("w") as out:
        for i, record in records.items():
            if record["level"] != active:
                active = record["level"]
                actual = lapack.rust.simd_level(levels[active])
                print("Instruction set", active, levels[active], actual)
                assert actual == levels[active], "Full probe requires AVX-512"
            n = record["n"]
            op = record["op"]
            key = record["type"] + op
            a = decode(record).copy(order="F")
            assert a.flags.f_contiguous and golden.raw(a.T) == record["a"]
            info = lapack.integers(1)
            result = dict(record)
            if op == "potrf":
                lapack.call(key, "L", n, a, n, info)
            else:
                pivots = lapack.integers(n)
                lapack.call(key, n, n, a, n, pivots, info)
                result["ipiv"] = (pivots - 1).tolist()
            result["info"] = int(info[0])
            result["out"] = golden.raw(a.T)
            out.write(json.dumps([i, result]) + "\n")


def condition(row):
    a = decode(row)
    dt = a.real.dtype
    if not np.isfinite(a).all():
        return "nonfinite", None
    if np.any((abs(a) > 0) & (abs(a) < np.finfo(dt).tiny)):
        return "subnormal", None
    if row["op"] == "potrf":
        s = np.linalg.eigvalsh(a.astype("D" if np.iscomplexobj(a) else "d"), UPLO="L")
        small = s[0]
    else:
        s = np.linalg.svdvals(a.astype("D" if np.iscomplexobj(a) else "d"))
        small = s[-1]
    scale = float(np.max(abs(s)))
    relative = float(small / scale) if scale else 0.0
    bound = row["n"] * np.finfo(dt).eps
    return ("near singular" if abs(relative) <= bound else "other finite"), relative


def compare(records):
    with (FILES / "reference-replay.jsonl").open("rb") as raw:
        wheel = select(raw)
    with (FILES / "replay.jsonl").open("rb") as raw:
        generated = select(raw)
    with (FILES / "fixed.jsonl").open("rb") as raw:
        fixed = dict(map(json.loads, raw))
    assert records == wheel
    assert fixed.keys() == generated.keys() == wheel.keys()
    summary = Counter()
    cats = Counter()
    worst = {}
    fields = ["Index", "Level", "Operation", "Type", "Order", "Input differs", "Info", "Regenerated info",
              "Fixed input info", "Pivot changed", "Output changed", "Classification", "Smallest relative value"]
    with (FILES / "matrix.tsv").open("w") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(fields)
        for i, a in records.items():
            b, c = generated[i], fixed[i]
            for field in ("level", "op", "n", "type"):
                assert a[field] == b[field] == c[field]
            different_input = b["a"] != a["a"]
            assert c["a"] == a["a"]
            if not different_input:
                assert b == c, (i, b.keys(), c.keys())
            ipiv = a.get("ipiv") != c.get("ipiv")
            changed = a["info"] != c["info"]
            cls, rel = condition(a)
            obs = dict(total=True, different_input=different_input, info_generated=a["info"] != b["info"],
                       info_fixed=changed, pivot_fixed=ipiv, different_output_fixed=c["out"] != a["out"])
            for k, v in obs.items():
                summary[k] += int(v)
            row = [i, a["level"], a["op"], a["type"], a["n"], different_input, a["info"], b["info"],
                   c["info"], ipiv, c["out"] != a["out"], cls, rel]
            writer.writerow(row)
            if changed:
                cats[a["op"], a["level"], cls] += 1
                if rel is not None:
                    worst[a["type"]] = max(worst.get(a["type"],0), abs(rel))
                if cls == "other finite":
                    print("Investigate", *row)
    print("Factorizations", dict(summary))
    print("Changed decisions", cats)
    print("Largest relative value at a decision", worst)
    (FILES / "summary.json").write_text(json.dumps(
        {"totals": dict(summary), "status": [[*k,v] for k,v in sorted(cats.items())], "largest": worst},
        indent=2
    ))


if MODE == "fetch":
    previous()
else:
    if MODE == "rust":
        sys.path.insert(0, str(CODE / "build/port"))
        sys.path.insert(0, str(CODE / "tools"))
    sys.path.insert(0, str(BRANCH / "tools/golden"))
    import golden
    import numpy as np
    with gzip.open(PATH) as original:
        data = select(original)
    if MODE == "rust":
        evaluate(data)
    else:
        compare(data)
