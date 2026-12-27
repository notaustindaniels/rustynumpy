"""Replay the pinned calls on the other branch. See docs/REPLAY.md.

The corpus includes arbitrary Python callbacks (even a sequence of interactions
with the same iterator). Use the original call drivers and serializer to rebuild
the inputs. Count a regular call only if its serialized inputs match the recorded
ones, including aliasing, initial contents, alignment and strides. The expected
outputs always come from the checked-in .jsonl.gz files. Never overwrite them.
"""

import argparse
import collections
import gzip
import hashlib
import io
import json
import os
import platform
import runpy
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REVISION = "fb1ebaea404eac9e1474e0f8cf68f85e3011c38b"
DIGEST = "4bdcaa0d605bdbb22467010d879e2e0110b77aa877274688ba0d72eb36f3cd02"
TOTAL = 855_978
RECORDS = "crates/*/tests/golden/*.jsonl.gz"
DRIVERS = "tools/golden/*.py"
# These scripts either generate source files or expect the private, unexported
# symbols of the reference wheel. Never look up a private function by searching
# the port's binary. Those records need their own kernel adapters.
SPECIAL = {
    "charmaps",
    "unicode_printable",
    "unicode_tables",
    "ufunc_table",
}
KEYS = ("op", "args", "kw", "bufs")


def files(source):
    return sorted([*source.glob(RECORDS), *source.glob(DRIVERS)])


def verify(source):
    """Check the original fixtures and drivers before importing any of them."""
    h = hashlib.sha256()
    paths = files(source)
    for p in paths:
        if p.is_symlink() or not p.resolve().is_relative_to(source.resolve()):
            raise ValueError(f"unexpected corpus path {p}")
        h.update(p.relative_to(source).as_posix().encode() + b"\0")
        h.update(hashlib.sha256(p.read_bytes()).digest())
    if len(paths) != 469 or h.hexdigest() != DIGEST:
        raise ValueError(f"expected the original files from {REVISION} in {source}")


def prepare(source):
    if source.exists():
        verify(source)
        return
    source.parent.mkdir(parents=True, exist_ok=True)
    args = ["git", "-C", ROOT]
    if subprocess.call([*args, "cat-file", "-e", REVISION], stderr=subprocess.DEVNULL):
        raise SystemExit(f"First run git fetch --no-tags --depth=1 origin {REVISION}")
    with tempfile.TemporaryDirectory(dir=source.parent) as tmp:
        data = subprocess.check_output([*args, "archive", REVISION, RECORDS, DRIVERS])
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as archive:
            for member in archive:
                if member.isfile():
                    archive.extract(member, tmp, filter="data")
        verify(Path(tmp))
        Path(tmp).rename(source)


def inventory(source):
    counts = {}
    for p in sorted(source.glob(RECORDS)):
        with gzip.open(p) as f:
            counts[p.parts[-4] + "/" + p.name.removesuffix(".jsonl.gz")] = sum(
                1 for _ in f
            )
    if sum(counts.values()) != TOTAL:
        raise ValueError("unexpected number of records")
    return counts


def drivers(source):
    for path in sorted(source.glob("tools/golden/gen_*.py")):
        name = path.stem.removeprefix("gen_")
        if name in SPECIAL:
            continue
        if name in ("arith_levels", "arith_random"):
            for level in ("base", "v3", "v4"):
                yield name + "-" + level, (path, "--level", level)
        elif name == "object_random":
            yield name, (path, "9500")
            yield name + "-times", (path, "--times")
        else:
            yield name, (path,)


def guard(work):
    """Keep the historical tests' temporary output inside their workspace."""

    def local(path, directory=-1):
        if isinstance(path, int):
            return True
        path = Path(os.fsdecode(path))
        if not path.is_absolute() and directory is not None and directory >= 0:
            # shutil.rmtree uses unlinkat with a file descriptor for the
            # containing directory. The driver may have changed cwd since.
            if sys.platform == "darwin":
                import fcntl

                location = fcntl.fcntl(directory, fcntl.F_GETPATH, bytes(1024))
                base = Path(os.fsdecode(location.split(b"\0", 1)[0]))
            else:
                base = Path(f"/proc/self/fd/{directory}").resolve(strict=True)
            path = base / path
        return path.resolve().is_relative_to(work)

    def audit(event, args):
        if event == "open":
            path, _, flags = args
            if not flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC):
                return
            if path == os.devnull or local(path):
                return
        elif event in {"os.rename", "os.symlink", "os.link"}:
            if all(local(p) for p in args[:2]):
                return
        elif event in {"os.remove", "os.rmdir", "os.mkdir", "os.chmod"}:
            if local(args[0], args[-1]):
                return
        elif event == "os.truncate":
            if local(args[0]):
                return
        elif event in {"socket.connect", "socket.getaddrinfo"}:
            raise PermissionError("replay is offline")
        else:
            return
        raise PermissionError(
            f"replay outside temporary directory: {event} {args[0]!r}"
        )

    sys.addaudithook(audit)


def worker(source, destination, port, adapter):
    # The parent has verified the exact bytes of this checkout before spawning.
    folder = source / "tools/golden"
    sys.path.insert(0, str(folder))
    if port:
        sys.path.insert(0, str(port))
    work = Path.cwd().resolve()
    guard(work)
    import golden
    import numpy as np

    if bool(port) != hasattr(np, "__rustynumpy_version__") or np.__version__ != "2.5.3":
        raise RuntimeError(f"unexpected numpy runtime: {np.__file__}")
    if port and not Path(np.__file__).resolve().is_relative_to(port / "numpy"):
        raise RuntimeError(f"unexpected port path: {np.__file__}")

    def capture(crate, topic, lines):
        if not golden.path(crate, topic).is_file():
            raise ValueError(f"unexpected topic {crate}/{topic}")
        target = destination / f"{crate}.{topic}.jsonl.gz"
        temporary = target.with_suffix(".tmp")
        with gzip.open(temporary, "wt", compresslevel=1, encoding="utf-8") as stream:
            for line in lines:
                stream.write(line + "\n")
        temporary.replace(target)

    # Redirect the sink. Preserve the driver's independent callables,
    # parameter generation, assertions, mutations and result encoding.
    from replay_support import arguments

    golden._write = capture
    arguments.bind(golden)
    if port and adapter == "blas":
        from replay_support import linalg

        return linalg.run_blas(folder / "gen_blas.py", golden)
    if port and adapter.startswith("lapack_"):
        from replay_support import linalg

        sys.modules["wheel_lapack"] = linalg
        if adapter == "lapack_multishift":
            return linalg.multishift(folder / "gen_lapack_multishift.py", golden)
        if adapter == "lapack_rounding":
            return linalg.run_rounding(folder / "gen_lapack_rounding.py", golden)
    if port and adapter == "pytext":
        from replay_support.text_math import bind_text

        bind_text(golden)
    if port and adapter == "cmath_fallback":
        from replay_support.text_math import run_fallback

        return run_fallback(golden)
    if port and adapter.startswith("datetime_"):
        from replay_support import datetime_calls

        sys.modules["datetime_internals"] = datetime_calls
    if port and adapter in ("type_resolvers", "ufunc_calls"):
        import legacy_resolver
        from numpy._rust import _replay

        # The driver explicitly asks for a cold cache before each of these
        # probes. The identity-hash table is private to the reference wheel.
        legacy_resolver.forget = _replay.reset_dispatch_cache
    path, *args = dict(drivers(source))[adapter]
    sys.argv = [str(path), *args]
    if adapter in ("dtype", "dtype_fuzz"):
        from replay_support import dtypes

        return dtypes.run(path, golden)
    runpy.run_path(str(path), run_name="__main__")


def replay(source, port, out, name, timeout):
    start = time.monotonic()
    with tempfile.TemporaryDirectory(dir=out) as temp:
        cwd = Path(temp).resolve()
        build = cwd / "records"
        build.mkdir()
        env = dict(os.environ)
        for key in (
            "PYTHONPATH",
            "PYTEST_PLUGINS",
            "NPY_DISABLE_CPU_FEATURES",
            "LIB_RANDOM",
        ):
            env.pop(key, None)
        for key in (
            "HOME",
            "TMPDIR",
            "TMP",
            "TEMP",
            "XDG_CACHE_HOME",
            "HYPOTHESIS_STORAGE_DIRECTORY",
        ):
            env[key] = str(cwd)
        env.update(
            PYTHONHASHSEED="0",
            PYTHONNOUSERSITE="1",
            PYTHONDONTWRITEBYTECODE="1",
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            RNP_NUM_THREADS="1",
            VECLIB_MAXIMUM_THREADS="1",
            PYTEST_ADDOPTS="-p no:cacheprovider",
            PYTHONFAULTHANDLER="1",
            TZ="UTC",
            NUMPY_SOURCE=str(ROOT / "third_party/numpy-2.5.3/numpy"),
        )
        if name == "ufunc_fused":
            # golden is imported here before the driver sets its feature mask.
            env["NPY_DISABLE_CPU_FEATURES"] = "X86_V4 AVX512_ICL AVX512_SPR"
        if name.startswith(("arith_levels-", "arith_random-")):
            env["NPY_DISABLE_CPU_FEATURES"] = {
                "base": "X86_V3 X86_V4 AVX512_ICL AVX512_SPR",
                "v3": "X86_V4 AVX512_ICL AVX512_SPR",
                "v4": "",
            }[name.rsplit("-", 1)[1]]
        with (out / "logs" / (name + ".log")).open("wb") as log:
            command = [
                sys.executable,
                "-B",
                Path(__file__).resolve(),
                "_worker",
                source,
                build,
                port or "",
                name,
            ]
            try:
                result = subprocess.run(
                    command,
                    cwd=cwd,
                    env=env,
                    stdout=log,
                    stderr=log,
                    timeout=timeout,
                    check=False,
                )
                status = result.returncode
            except subprocess.TimeoutExpired:
                status = "timeout"
        topics = []
        for output in sorted(build.glob("*.jsonl.gz")):
            topics.append(output.name.removesuffix(".jsonl.gz").replace(".", "/", 1))
            output.replace(out / "records" / output.name)
    return {
        "returncode": status,
        "topics": topics,
        "seconds": round(time.monotonic() - start, 2),
    }


def dump(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def input_key(row):
    return dump({k: row[k] for k in KEYS if k in row})


def short(value, limit=200):
    text = dump(value)
    return text if len(text) <= limit else text[:limit] + "..."


def rows(path, names):
    """Resolve file-local indices before comparing the values they designate.

    Resolver sweeps intern their results in the first record. Equal integers
    can refer to different errors and one new error can renumber the entire
    table. Dtype equality groups use the first spec in that group as its key.
    """
    outcomes = None
    classes = {}
    with gzip.open(path) as stream:
        for line in stream:
            row = json.loads(line)
            if "outcomes" in row:
                outcomes = [names.setdefault(v, len(names)) for v in row["outcomes"]]
                row["outcomes"] = sorted(outcomes)
            elif outcomes is not None:
                row["r"] = [outcomes[i] for i in row["r"]]
            if "class" in row and "spec" in row:
                spec = (row["spec"], row.get("align", False))
                row["class"] = classes.setdefault(row["class"], spec)
            yield row


def fields(old, new):
    return {
        key: [short(old.get(key)), short(new.get(key))]
        for key in sorted(old.keys() | new.keys())
        if key not in old or key not in new or dump(old[key]) != dump(new[key])
    }


def compare_topic(expected, observed, record, coverage=None):
    """Return one classification per recorded call, irrespective of execution order."""
    exact = collections.Counter()
    inputs = collections.defaultdict(collections.deque)
    # Keep schemas without an input key separate from ordinary calls.
    # A compact checksum can cover a whole matrix or a sequence of steps.
    kernels = {}
    names = {}
    for index, row in enumerate(rows(observed, names)):
        if "op" in row and "args" in row:
            inputs[input_key(row)].append(row)
        else:
            key = dump(row)
            exact[key] += 1
            kernels[index] = key
    counts = collections.Counter()
    for index, old in enumerate(rows(expected, names)):
        change = {}
        if "op" in old and "args" in old:
            matches = inputs.get(input_key(old))
            if matches:
                new = matches.popleft()
                kind = "match" if dump(old) == dump(new) else "different"
                if kind == "different":
                    change = fields(old, new)
            else:
                kind = "unmatched_input"
        else:
            # Kernel records have independent schemas, sometimes compacted
            # to checksums of whole vectors. Never count a match by index.
            key = dump(old)
            if exact[key]:
                exact[key] -= 1
                kind = "kernel_match"
            else:
                kind = "kernel_difference"
                if index in kernels:
                    # A diagnostic hint, not an assertion of equal inputs.
                    change["same_position"] = fields(old, json.loads(kernels[index]))
        counts[kind] += 1
        if kind not in ("match", "kernel_match"):
            record(index, kind, old.get("op", old.get("f")), change)
    surplus = sum(map(len, inputs.values()))
    if coverage is not None:
        coverage.update(
            regular_records=counts["match"]
            + counts["different"]
            + counts["unmatched_input"],
            regular_outputs=counts["match"] + counts["different"] + surplus,
            kernel_records=counts["kernel_match"] + counts["kernel_difference"],
            kernel_outputs=len(kernels),
        )
    extra = surplus + sum(exact.values())
    if extra:
        counts["unpaired_outputs"] = extra
    return dict(counts)


def markdown(summary):
    """Report original records separately from excess outputs of the drivers."""
    totals = collections.Counter(summary["totals"])
    runs = summary["runs"]
    failures = sum(bool(v["returncode"]) for v in runs.values())
    lines = [
        "## NumPy 2.5.3 replay",
        "",
        (
            f"{summary['count']:,} records in {len(summary['topics']):,} files. "
            f"{failures} of {len(runs)} drivers failed."
        ),
        "",
        "| Recorded rows | Matched | Different | Unmatched input |",
        "| --- | ---: | ---: | ---: |",
        (
            f"| Calls | {totals['match']:,} | {totals['different']:,} "
            f"| {totals['unmatched_input']:,} |"
        ),
        (
            f"| Kernel results | {totals['kernel_match']:,} "
            f"| {totals['kernel_difference']:,} | — |"
        ),
        "",
        (
            f"{totals['missing']:,} records lacked an output file. "
            f"{totals['unpaired_outputs']:,} unpaired generated rows are counted separately."
        ),
        "",
        (
            "See `summary.json` for counts by topic and `differences.jsonl.gz` "
            "for the full comparison."
        ),
        "",
    ]
    return "\n".join(lines)


def compare(source, out, counts, runs):
    totals = collections.Counter()
    topics = {}
    coverage = {}
    with gzip.open(
        out / "differences.jsonl.gz", "wt", compresslevel=3, encoding="utf-8"
    ) as log:
        for topic, n in counts.items():
            crate, stem = topic.split("/")
            old = source / f"crates/{crate}/tests/golden/{stem}.jsonl.gz"
            new = out / "records" / f"{crate}.{stem}.jsonl.gz"

            def record(index, kind, op, change, topic=topic):
                log.write(dump([topic, index, kind, op, change]) + "\n")

            if new.is_file():
                coverage[topic] = {}
                result = compare_topic(old, new, record, coverage[topic])
            else:
                result = {"missing": n}
            if sum(result.values()) - result.get("unpaired_outputs", 0) != n:
                raise RuntimeError(f"lost records for {topic}")
            totals.update(result)
            topics[topic] = result
    summary = {
        "revision": REVISION,
        "count": sum(counts.values()),
        "totals": dict(totals),
        "topics": topics,
        "coverage": coverage,
        "runs": runs,
        "python": sys.version,
        "platform": platform.platform(),
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (out / "summary.md").write_text(markdown(summary), encoding="utf-8")
    print(dump(totals), flush=True)
    return bool(
        set(totals) - {"match", "kernel_match"}
        or any(v["returncode"] for v in runs.values())
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run", "compare"])
    parser.add_argument("--source", type=Path, default=ROOT / "build/golden" / REVISION)
    parser.add_argument("--output", type=Path, default=ROOT / "build/replay")
    parser.add_argument("--driver", action="append", default=[])
    parser.add_argument("--timeout", type=int, default=900)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--port", type=Path)
    group.add_argument("--reference", action="store_true")
    options = parser.parse_args()
    source, out = options.source.resolve(), options.output.resolve()
    prepare(source)
    counts = inventory(source)
    print(f"{len(counts)} files, {sum(counts.values())} records")
    if options.action == "prepare":
        return 0
    if options.action == "compare":
        return compare(
            source, out, counts, json.loads((out / "runs.json").read_bytes())
        )
    port = options.port.resolve() if options.port else None
    if not port and not options.reference:
        parser.error("choose --port DIR or --reference")
    names = dict(drivers(source))
    if set(options.driver) - names.keys():
        parser.error(f"unknown driver in {options.driver}")
    if out.exists() and any(out.iterdir()):
        parser.error("choose an empty output directory to avoid mixing two runs")
    for sub in ("logs", "records"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    runs = {}
    for name in options.driver or names:
        result = replay(source, port, out, name, options.timeout)
        runs[name] = result
        print(
            name,
            result["returncode"],
            result["seconds"],
            len(result["topics"]),
            flush=True,
        )
        (out / "runs.json").write_text(json.dumps(runs, indent=2) + "\n")
    if options.driver:
        counts = {topic: counts[topic] for r in runs.values() for topic in r["topics"]}
    return compare(source, out, counts, runs)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        base, dest, package, name = sys.argv[2:]
        worker(Path(base), Path(dest), Path(package) if package else None, name)
    else:
        sys.exit(main())
