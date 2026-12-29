"""Check changed replay verdicts against both pinned inputs and both recorded output trees."""

import base64
import gzip
import json
import math
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

import replay_golden as golden
from verify_results import TEMP, RESULT, api, dump, fetch, full_differences, tsv, digest


def raw(value):
    prefix, encoded = value.split(":")
    dt = prefix.lstrip("<")
    fmt = {"f4": "f", "f8": "d", "c8": "f", "c16": "d"}[dt]
    payload = base64.b64decode(encoded, validate=True)
    fields = struct.Struct("<" + fmt)
    return [(fields.unpack_from(payload, i)[0], payload[i:i + fields.size].hex())
            for i in range(0, len(payload), fields.size)]


def vector_analysis(source, directory, entries):
    differences = defaultdict(set)
    for topic, index, kind, op, fields in entries:
        if kind == "kernel_difference":
            differences[topic].add(index)
    lines = [["Topic", "Row", "Op", "Dtype", "Field", "Count", "Classification", "Max scaled", "Example"]]
    for topic in ("core/arith_ext_kernels", "fft/pocketfft", "math/blas"):
        area, name = topic.split("/")
        old = source / f"crates/{area}/tests/golden/{name}.jsonl.gz"
        new = directory / f"records/{area}.{name}.jsonl.gz"
        names = {}
        stats = Counter()
        worst = defaultdict(float)
        skipped = Counter()
        for i,(a,b) in enumerate(zip(golden.rows(old,names), golden.rows(new,names), strict=True)):
            if i not in differences[topic]:
                continue
            changed = set(golden.fields(a,b))
            op = a.get("f", a.get("op"))
            allowed = ({"ab","ax","dot","vdot"} if op == "special" else
                       {"out"} if topic == "math/blas" else {"out", "y"})
            if not changed or changed - allowed:
                skipped[tuple(sorted(changed))] += 1
                continue
            for field in sorted(changed):
                if not isinstance(a[field], str) or ":" not in a[field]:
                    skipped["type"] += 1
                    continue
                dtype = a[field].split(":")[0]
                if dtype.lstrip("<") not in {"f4", "f8", "c8", "c16"}:
                    skipped[dtype] += 1
                    continue
                assert b[field].split(":")[0] == dtype
                totals = Counter()
                scale = defaultdict(float)
                example = {}
                for j, ((x, xb), (y, yb)) in enumerate(zip(raw(a[field]), raw(b[field]), strict=True)):
                    if xb == yb:
                        continue
                    if math.isnan(x) and math.isnan(y):
                        tag = "NaN payload or sign"
                    elif x == y:
                        assert x == y == 0
                        tag = "sign of zero"
                    elif math.isfinite(x) and math.isfinite(y):
                        tag = "finite"
                        denom = max(abs(x), abs(y), 1)
                        scale[tag] = max(scale[tag], abs(x/denom - y/denom))
                    else:
                        tag = "nonfinite"
                    totals[tag] += 1
                    example.setdefault(tag, [j, x, y, xb, yb])
                for tag, count in totals.items():
                    stats[dtype,tag] += count
                    worst[dtype,tag] = max(worst[dtype,tag], scale[tag])
                    lines.append([topic,i,op,dtype,field,count,tag,scale[tag],example[tag]])
                    if tag == "nonfinite" or scale[tag] > 1e-5:
                        print("Inspect", lines[-1])
                    if topic.startswith("core/"):
                        j = example[tag][0] // 2
                        print("Power", i, tag, count, example[tag], raw(a["x"])[2*j:2*j+2], raw(a["y"])[:2])
        print("Components", topic, len(differences[topic]), stats, "maxima", dict(worst), "other fields", skipped)
    dump("vectors.tsv", tsv(lines))

    # A digest may describe an entire matrix. Report every positional
    # change without treating the row number as proof of equal inputs.
    rows = [["Topic", "Operation", "Changed fields", "Count"]]
    positions = [["Topic", "Position", "Operation", "Field", "First", "Second"]]
    for topic in sorted(differences):
        fields = Counter()
        flags = Counter()
        for area, i, kind, op, record in entries:
            if area != topic or kind != "kernel_difference":
                continue
            keys = record.get("same_position", {})
            fields[str(op), ",".join(keys)] += 1
            for key, data in keys.items():
                if key in ("info", "status", "ierr", "err", "converged", "rank", "nfound", "ok"):
                    flags[key] += 1
                    positions.append([topic, i, op, key, *data])
        for names, count in fields.most_common():
            rows.append([topic, *names, count])
        print("Kernel positions", topic, sum(fields.values()), fields.most_common(5), flags)
    dump("kernel-fields.tsv", tsv(rows))
    dump("kernel-status.tsv", tsv(positions))


def load(run_id, revision, label, source):
    run = api(f"runs/{run_id}")
    assert run["head_sha"].startswith(revision) and run["head_repository"]["full_name"] == "notaustindaniels/rustynumpy"
    assert run["path"] == ".github/workflows/replay.yml"
    assert run["status"] == "completed" and run["run_attempt"] == 1
    desc = dict(head_sha=run["head_sha"], archives={})
    files = api(f"runs/{run_id}/artifacts")["artifacts"]
    records = {}
    for output, name in [("port", "replay"),("wheel", "reference-replay")]:
        directory = TEMP / label / output
        base = directory / "records"
        base.mkdir(parents=True, exist_ok=True)
        with fetch(desc, files, name) as z:
            summary = json.loads(z.read("summary.json"))
            entries = [json.loads(s) for s in gzip.decompress(z.read("differences.jsonl.gz")).splitlines()]
            for topic in summary["topics"]:
                filename = topic.replace("/", ".") + ".jsonl.gz"
                path = "records/" + filename
                if path in z.namelist():
                    (base / filename).write_bytes(z.read(path))
        print("Replay", label, output, summary["totals"])
        assert summary["revision"] == golden.REVISION and summary["count"] == golden.TOTAL
        assert len(summary["runs"]) == 147 and all(x["returncode"] == 0 for x in summary["runs"].values())
        assert all(row[2] in ("different","kernel_difference") for row in entries)
        examples = []
        compare = dict(full_differences(source, directory, entries, examples))
        assert len(compare) == summary["totals"]["different"]
        records[output] = compare
        if output == "port" and label == "after":
            vector_analysis(source, directory, entries)
        dump(f"{label}/{name}.json", summary)
        dump(f"{label}/{name}.jsonl", b"".join(
            (golden.dump(x) + "\n").encode() for x in examples))
    dump(f"{label}/sources.json", desc)
    return records


def compare_kernel_outputs(source):
    """Compare entire kernel results, including differences inside a failed CRC row."""
    table = [["Build", "Topic", "Position", "Operation", "Fields", "Prior SHA256", "New SHA256"]]
    for side in ("port", "wheel"):
        counts = Counter()
        for left in sorted((TEMP / "before" / side / "records").glob("*.jsonl.gz")):
            right = TEMP / "after" / side / "records" / left.name
            assert right.is_file()
            topic = left.name.removesuffix(".jsonl.gz").replace(".", "/", 1)
            def collect(path, names):
                return [r for r in golden.rows(path, names) if not ("op" in r and "args" in r)]
            names = {}
            a = collect(left, names)
            b = collect(right, names)
            for i, (before, after) in enumerate(zip(a, b, strict=True)):
                if golden.dump(before) == golden.dump(after):
                    continue
                operation = before.get("op") or before.get("f")
                counts[topic, str(operation)] += 1
                table.append([side, topic, i, operation, ",".join(golden.fields(before, after)),
                              digest(golden.dump(before).encode()), digest(golden.dump(after).encode())])
        print("Full kernel changes", side, sum(counts.values()), counts.most_common(20))
    dump("changed-kernel-outputs.tsv", tsv(table))


def main():
    assert __debug__
    source = TEMP / "original"
    golden.prepare(source)
    golden.inventory(source)
    runs = [x.split(":") for x in sys.argv[1:]]
    old, new = [load(int(n), rev, label, source) for (n,rev), label in zip(runs, ("before", "after"), strict=True)]
    lines = [["Side", "Topic", "Row", "Operation", "Original", "Previous", "Now", "Change", "Previous kinds", "Current kinds"]]
    for side in old:
        totals = Counter()
        for key in sorted(set(old[side]) | set(new[side])):
            a, b = old[side].get(key), new[side].get(key)
            ref = a or b
            if a and b:
                assert a[2] == b[2]
            sha, shb = (row[3] if row else ref[2] for row in (a, b))
            if sha == shb:
                continue
            action = "new" if not a else "fixed" if not b else "different"
            totals[action] += 1
            lines.append([side, *key, ref[0], ref[2], sha, shb, action, a[4] if a else "", b[4] if b else ""])
            if sum(totals.values()) < 45:
                print("Change", side, *key, ref[0], action, *lines[-1][-2:])
        print("Changes", side, totals)
    dump("changes.tsv", tsv(lines))
    compare_kernel_outputs(source)
    rows = [digest(p.read_bytes())+"  "+str(p.relative_to(RESULT)) for p in sorted(RESULT.rglob("*")) if p.is_file()]
    dump("SHA256SUMS", ("\n".join(rows)+"\n").encode())


if __name__ == "__main__":
    main()
