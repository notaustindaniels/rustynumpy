"""Read-only verification of the public test artifacts for the C ABI work.

Only data files are read from artifacts. The reporter, rather than any
downloaded code, checks the outcome of every test and every replay record.
"""

import csv
import gzip
import hashlib
import html
import io
import itertools
import json
import lzma
import math
import os
import re
import subprocess
import sys
import time
import zipfile
from collections import Counter, defaultdict, deque
from functools import cache
from pathlib import Path

import replay_golden as golden
from describe_replay import classify

SOURCE = Path(__file__).resolve().parents[1]
PLAN = json.loads((SOURCE / "tools/verification.json").read_text())
RESULT = Path(os.environ["RUNNER_TEMP"]) / "evidence"
TEMP = Path(os.environ["RUNNER_TEMP"]) / "inputs"
SLUG = os.environ["GITHUB_REPOSITORY"]
BASE = "https://github.com/" + SLUG
CODE = PLAN["source"]
RECORD = ("reference", "port")
POSITIVE = {"passed", "xpassed"}
NORMAL = POSITIVE | {"skipped", "failed", "xfailed"}
VERSIONS = {
    "numpy": "2.5.3", "scipy": "1.18.1", "pandas": "3.1.2", "matplotlib": "3.11.2",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def dump(name, data):
    target = RESULT / name
    target.parent.mkdir(exist_ok=True, parents=True)
    if not isinstance(data, bytes):
        data = (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode()
    target.write_bytes(data)


def tsv(rows):
    out = io.StringIO()
    csv.writer(out, delimiter="\t", lineterminator="\n").writerows(rows)
    return out.getvalue().encode()


def api(path, *, binary=False):
    endpoint = f"repos/{SLUG}/actions/{path}"
    for attempt in range(4):
        try:
            # Logs can contain Rust compiler colors. Consume them in memory only.
            options = ["--allow-escape-sequences"] if binary and path.endswith("/logs") else []
            data = subprocess.check_output(["gh", "api", *options, endpoint], timeout=180)
            return data if binary else json.loads(data)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


@cache
def sources(revision):
    assert re.fullmatch("[0-9a-f]{40}", revision)
    result = {}
    for path in ("crates", "python", "tools/vendor_numpy.py", "tools/dev.py",
                 "Cargo.toml", "Cargo.lock", "tools/test_worker.py"):
        result[path] = subprocess.check_output(
            ["git", "rev-parse", f"{revision}:{path}"], text=True
        ).strip()
    return result


def info(item):
    n = item["id"]
    run = api(f"runs/{n}")
    assert run["head_repository"]["full_name"] == SLUG
    assert run["head_branch"] in ("main", "capi/compatibility", "capi/verification")
    assert run["path"] == ".github/workflows/" + item["workflow"] + ".yml"
    assert run["head_sha"].startswith(item["revision"])
    assert run["status"] == "completed" and run["conclusion"] in ("success", "failure")
    attempt = run["run_attempt"]
    earlier_jobs = []
    if item.get("cancelled_jobs"):
        assert attempt == 2 and run["conclusion"] == "success"
        prior = api(f"runs/{n}/attempts/1")
        assert prior["conclusion"] == "cancelled" and prior["head_sha"] == run["head_sha"]
        jobs1 = api(f"runs/{n}/attempts/1/jobs?per_page=100")
        assert jobs1["total_count"] == len(jobs1["jobs"])
        assert all(j["conclusion"] in ("success", "cancelled") for j in jobs1["jobs"])
        earlier_jobs = [j for j in jobs1["jobs"] if j["conclusion"] == "cancelled"]
        assert sorted(j["id"] for j in earlier_jobs) == sorted(item["cancelled_jobs"])
    else:
        assert attempt == 1, (n, attempt)
    checked = run["head_sha"]
    if item["workflow"] in ("whole-mac", "signal-component", "signal-cli", "mpl-cli", "native-events", "mac-tornado"):
        assert run["head_sha"] == item["revision"] and run["head_branch"] == "capi/verification"
        workflow = subprocess.check_output(["git","show",checked+":"+run["path"]], text=True)
        assert "          ref: " + CODE + "\n          path: code\n" in workflow
        checked = CODE
    if item["workflow"] == "resize-owners":
        assert run["head_branch"] == "capi/verification" and checked==item["revision"]
        def git(*args):
            return subprocess.check_output(["git",*args],text=True).strip()
        workflow=git("show",checked+":"+run["path"])
        assert "ref: "+item["before"] in workflow and "cp " in workflow
        assert 'cp "$path/io.rs" crates/rustynumpy-python/src/capi/io.rs' in workflow
        assert git("diff","--name-only",item["before"],CODE,"--",*sources(CODE))=="crates/rustynumpy-python/src/capi/io.rs"
        assert "python tests/capi/layout.py build/port" in workflow
        for file in ("resize.c","resize.py","io.rs"):
            real=("crates/rustynumpy-python/src/capi/" if file=="io.rs" else "tests/capi/")+file
            assert git("rev-parse",CODE+":"+real)==git("rev-parse",checked+":tools/count-owners/"+file)
        assert git("diff","--name-only",item["before"],CODE,"--","tests/capi/layout.c","tests/capi/layout.py","tests/capi/slot_reads.py")==""
        checked=CODE
    if item["workflow"] == "consumer-abi":
        assert checked == item["revision"] and run["head_branch"]=="capi/verification"
        workflow = subprocess.check_output(["git","show",checked+":"+run["path"]],text=True)
        assert "          ref: " + CODE + "\n" in workflow
        assert "tests/capi/layout.py " in workflow and "tests/capi/slot_reads.py " in workflow
        assert "tests/capi/interop.py " in workflow and "tests/capi/longdouble.py" in workflow
        checked = CODE
    if item["workflow"] == "wheel-consumers":
        assert checked == item["revision"] and run["head_branch"] == "capi/verification"
        workflow = subprocess.check_output(["git","show",checked+":"+run["path"]],text=True)
        assert "run-id: "+str(item["packages_id"])+"\n" in workflow
        assert CODE in workflow
        original = api("runs/"+str(item["packages_id"]))
        assert original["head_sha"]==CODE and original["conclusion"]=="success"
        assert original["path"]==".github/workflows/release.yml"
        checked = CODE
    assert sources(checked) == sources(CODE), n
    jobs = api(f"runs/{n}/jobs?per_page=100")
    assert jobs["total_count"] == len(jobs["jobs"])
    files = api(f"runs/{n}/artifacts?per_page=100")
    assert files["total_count"] == len(files["artifacts"])
    desc = {k: run[k] for k in ("head_sha", "html_url", "name", "conclusion", "run_attempt", "created_at")}
    desc["jobs"] = [{
        "name": job["name"], "url": job["html_url"], "conclusion": job["conclusion"],
        "failed_steps": [s["name"] for s in job["steps"] if s["conclusion"] == "failure"],
    } for job in jobs["jobs"]]
    if earlier_jobs:
        completed = {j["name"] for j in jobs["jobs"] if j["conclusion"] == "success"}
        assert all(j["name"] in completed for j in earlier_jobs)
        desc["superseded_jobs"] = [
            dict(name=j["name"], url=j["html_url"], conclusion=j["conclusion"]) for j in earlier_jobs
        ]
    desc["sources"] = sources(checked)
    desc["tested_tree"] = checked
    desc["archives"] = {}
    print(f"{n} {item['label']} {desc['conclusion']}", flush=True)
    return desc, files["artifacts"]


def fetch(desc, files, name):
    meta, = [f for f in files if f["name"] == name]
    assert meta["workflow_run"]["head_sha"] == desc["head_sha"]
    assert not meta["expired"]
    raw = api(f"artifacts/{meta['id']}/zip", binary=True)
    assert len(raw) == meta["size_in_bytes"] < 200_000_000
    assert "sha256:" + digest(raw) == meta["digest"]
    desc["archives"][name] = {k: meta[k] for k in ("id", "digest", "size_in_bytes")}
    z = zipfile.ZipFile(io.BytesIO(raw))
    assert len(z.namelist()) == len(set(z.namelist()))
    assert sum(member.file_size for member in z.infolist()) < 2_000_000_000
    return z


def targets(item, pkg):
    groups = PLAN["components"][pkg]
    if item["workflow"] == "installed":
        roots = {"pandas": ["pandas/tests"], "scipy": ["scipy"],
                 "matplotlib": sorted(itertools.chain.from_iterable(groups.values()))}
        return {pkg + ".all": roots[pkg]}
    if item.get("group"):
        group = item["group"]
        return {group: groups[group]}
    if item.get("single"):
        return {pkg + ".all": sorted(itertools.chain.from_iterable(groups.values()))}
    return groups


def load_side(z, prefix, side, item, pkg):
    root = prefix + side + "/"
    reports = {}
    ids = set()
    identities = set()
    first = None
    expected = targets(item, pkg)
    for path in sorted(z.namelist()):
        if not (path.startswith(root) and path.endswith(".json")):
            continue
        row = json.loads(z.read(path))
        group = row["group"]
        assert path == root + group + ".json"
        assert group in expected and group not in reports
        assert sorted(row["targets"]) == sorted(expected[group])
        assert row["implementation"] == side
        assert row["attempts"] == 1 and row["tests"]
        env = row["environment"]
        assert env["isolated"] and env["python"].startswith("3.13.")
        if item.get("managed"):
            assert env["python"].startswith("3.13.18 ")
        assert all(env["packages"][k] == v for k, v in VERSIONS.items())
        if item["workflow"] == "installed":
            assert set(env["wheel_code"]) == {pkg}
            packages = {k.lower(): v for k,v in env["packages"].items()}
            extras = {"scipy":{"numba": "0.68.1", "sparse": "0.19.3"},
                      "matplotlib":{"tornado": "6.6.2"},
                      "pandas":{"pyarrow": "27.0.0", "numexpr": "2.14.2", "bottleneck": "1.6.1"}}[pkg]
            if item.get("extended"):
                assert all(packages[k] == v for k,v in extras.items())
            else:
                assert not (packages.keys() & extras.keys())
            assert env["mode"] == "installed"
            assert sorted(path.replace(".", "/") for path in env["pyargs"]) == sorted(expected[group])
            assert env["test_modules"] == {"scipy":340, "pandas":981, "matplotlib":101}[pkg]
            if side == "reference":
                assert row["numpy_record"]["files"] > 0
            else:
                assert row["numpy_record"] is None
        else:
            assert set(env["wheel_code"]) == {"numpy", pkg}
        if first is None:
            first = env
        assert first == env
        assert ids.isdisjoint(row["tests"]), group
        ids.update(row["tests"])
        assert all(result[0] in NORMAL for result in row["tests"].values())
        identities.add(row["numpy_sha256"])
        reports[group] = row
    assert reports.keys() == expected.keys(), (root, reports.keys(), expected.keys())
    identity, = identities
    return reports, first, identity


def recheck(left, right):
    """Only pair unambiguous single-parameter shifts between two passes."""
    names = []
    for side in (left, right):
        by_key = defaultdict(list)
        for key, parts in side["float_parameters"].items():
            if key in side["tests"]:
                by_key[tuple(parts[:-1])].append(key)
        names.append(by_key)
    mapping = {}
    for key in names[0].keys() & names[1].keys():
        if len(names[0][key]) != 1 or len(names[1][key]) != 1:
            continue
        old, new = (m[key][0] for m in names)
        if old in right["tests"] or new in left["tests"]:
            continue
        a, b = left["float_parameters"][old][-1], right["float_parameters"][new][-1]
        x, y = map(float.fromhex, (a, b))
        if (left["tests"][old][0] == right["tests"][new][0] == "passed"
                and math.isfinite(x) and math.isfinite(y) and x != y and math.nextafter(x, y) == y):
            mapping[old] = (new, [a, b])
    return mapping


def pair(z, prefix, item, pkg):
    a, env, old = load_side(z, prefix, "reference", item, pkg)
    b, env2, new = load_side(z, prefix, "port", item, pkg)
    assert env == env2 and old != new
    outcomes = {s: Counter() for s in RECORD}
    changes = []
    shared = []
    reasons = {}
    lines = [["Group", "NumPy", "Port", "Test ID", "Port ID if different"]]
    for group, left in a.items():
        right = b[group]
        assert left["targets"] == right["targets"]
        mapping = recheck(left, right)
        excluded = {entry[0] for entry in mapping.values()}
        for ident in sorted((left["tests"].keys() | right["tests"].keys()) - excluded):
            target, labels = mapping.get(ident, (ident, []))
            before, why = left["tests"].get(ident, ["missing", ""])
            after, detail = right["tests"].get(target, ["missing", ""])
            if "::test_other_signal_before_sigint[" in ident and "MPLBACKEND=macosx-" in ident:
                print("Mac GUI outcome",item["id"],ident,before,after)
            if before != after or labels:
                change = dict(id=ident, reference=before, port=after,
                              reference_reason=why, port_reason=detail,
                              lost_pass=before in POSITIVE and after not in POSITIVE)
                if labels:
                    # Verify the one documented parameter drift on these hosts.
                    # Stop the evidence check for any new case or floating-point pair.
                    x, y = map(float.fromhex, labels)
                    assert pkg == "scipy" and "::test_numerical_stability_pi[" in ident, (ident, target)
                    assert {x, y} == {float("9.999999999999999e-06"), float("1e-05")}, labels
                    print("Parameter rounding", ident, target, labels)
                    change.update(port_id=target, parameter_hex=labels)
                changes.append(change)
            if before == after == "failed":
                shared.append(ident)
                reasons[ident] = {"wheel": why, "port": detail}
            outcomes["reference"][before] += 1
            outcomes["port"][after] += 1
            lines.append([group, before, after, ident, target if labels else ""])
    reported = json.loads(z.read(prefix + "differences.json"))
    assert sorted(changes, key=lambda d: d["id"]) == sorted(reported, key=lambda d: d["id"])
    t = tsv(lines)
    sha = digest(t)
    dump(f"tests/{sha}.tsv", t)
    summary = dict(item, package=pkg, trial=prefix.rstrip("/"), environment=env, outcomes=outcomes,
                   reference_sha256=old, port_sha256=new, table_sha256=sha, changes=changes,
                   shared_failures=shared, shared_reasons=reasons, targets=targets(item, pkg))
    sub = item.get("system", "")
    if sub:
        sub += "/"
        summary["reference_wheel"] = next(iter(a.values()))["numpy_record"]
    tag = f"{item['id']}/{sub}{pkg}/" + ("whole/" if item.get("additional") else "") + prefix
    if any(c["reference"] != c["port"] for c in changes):
        summary["changed_logs"] = []
        for side,data in (("reference",a),("port",b)):
            groups = [group for group,record in data.items() if any(
                ch["reference"]!=ch["port"] and ch["id"] in record["tests"] for ch in changes)]
            for group in groups:
                path = prefix+side+".log" if item.get("system") else prefix+side+"/"+group+".log"
                if path not in z.namelist():
                    print("No separate pytest console log for", item['id'], path)
                    continue
                content = z.read(path)
                name = "pairs/"+tag+side+"-"+group+".txt"
                dump(name,content)
                log = content.decode(errors="replace")
                flags = []
                for value in ("TimeoutExpired", "proc.wait_for('DRAW')", "proc.wait_for('SIGUSR1')",
                              "proc.communicate(timeout=", "test_other_signal_before_sigint[show"):
                    if value in log:
                        flags.append(value)
                summary["changed_logs"].append(dict(side=side, path=name, sha256=digest(content), flags=flags))
                print("Preserved output",item["id"],side,group,len(content),flags)
    dump(f"pairs/{tag}outcomes.json", summary)
    before, after = (sum(outcomes[s][k] for k in POSITIVE) for s in RECORD)
    unequal = sum(c["reference"] != c["port"] for c in changes)
    print(f"{pkg} {prefix} {before} {after} changed={unequal} labels={len(changes)-unequal} shared={len(shared)}", flush=True)
    print("Outcomes", item.get("system", item["label"]), pkg, *(dict(outcomes[side]) for side in RECORD))
    if item["workflow"] == "installed" and shared:
        for ident in shared:
            print("Failed under both", ident, str(reasons[ident]["wheel"])[:180])
    for row in changes:
        if row["reference"] != row["port"]:
            print(row["id"], row["reference"], "=>", row["port"])
    return summary


def suites(item, desc, files):
    pkgs = item.get("packages", ["scipy", "pandas", "matplotlib"])
    assert sorted("comparison-" + k for k in pkgs) == sorted(
        k["name"] for k in files if k["name"].startswith("comparison-")
    )
    for pkg in pkgs:
        with fetch(desc, files, "comparison-" + pkg) as z:
            if item.get("repeat"):
                variation = json.loads(z.read("variation.json"))
                dump(f"pairs/{item['id']}/{pkg}/variation.json", variation)
                for num in range(1, 5):
                    yield pair(z, f"trial-{num}/", item, pkg)
            else:
                yield pair(z, "", item, pkg)
    if item.get("also_pandas"):
        with fetch(desc, files, "session-pandas") as z:
            yield pair(z, "", dict(item, single=True, additional=True), "pandas")
    else:
        assert all(f["name"] != "session-pandas" for f in files)


def interop(n, desc, files):
    with fetch(desc, files, "downstream-interop") as z:
        record = json.loads(z.read("comparison.json"))
        image = z.read("figure.png")
        if "installed/comparison.json" in z.namelist():
            assert z.read("installed/comparison.json") == z.read("comparison.json")
            assert z.read("installed/figure.png") == image
            desc["clean_installation_checked"] = True
            dump(f"interop/{n}/installed/comparison.json", record)
    assert record.keys() == {
        "/".join((side, *order)) for side in RECORD
        for order in itertools.permutations(["scipy", "pandas", "matplotlib"])
    }
    first = next(iter(record.values()))
    for metrics in record.values():
        assert metrics == first and not metrics["changed"]
        assert metrics["packages"] == VERSIONS
        assert metrics["filter_checks"] == 18 and metrics["canvas"] == [1000, 400]
        assert metrics["sha256"]["figure.png"] == digest(image)
    dump(f"interop/{n}/comparison.json", record)
    dump(f"interop/{n}/figure.png", image)
    print("All 12 processes agree", n, digest(image))


def numpy_check(name, wheel, new, previous=None):
    """Check both the usual NumPy denominator and every prior pass and XPASS."""
    data = {"wheel": json.loads(lzma.decompress(wheel)), "port": json.loads(new)}
    if previous is not None:
        data["previous"] = json.loads(previous)
    for obj in data.values():
        for k in ("platform", "python version", "numpy version"):
            assert obj["about"][k] == data["wheel"]["about"][k]
    assert not data["wheel"]["about"]["rustynumpy version"]
    assert data["port"]["about"]["rustynumpy version"]
    kinds = {key: {(f, t): v[0] for f, rows in report["files"].items()
                   for t, v in rows.items() if t} for key, report in data.items()}
    table = [["Test", *kinds]]
    for key in sorted(set().union(*kinds.values())):
        table.append(["::".join(key), *(k.get(key, "missing") for k in kinds.values())])
    wins = {k: {test for test, result in rows.items() if result in POSITIVE}
            for k, rows in kinds.items()}
    assert all(len(v) > 45000 for v in wins.values())
    regular = {k for k, v in kinds["wheel"].items() if v == "passed"}
    f2py = {key for key in regular if key[0].startswith("f2py/")}
    prior = wins.get("previous", set())
    current = wins["port"]
    report = {
        "platform": data["port"]["about"],
        "counts": {k: Counter(v.values()) for k, v in kinds.items()},
        "regular": [len(regular & current), len(regular)],
        "including_xpass": [len(current & wins["wheel"]), len(wins["wheel"])],
        "f2py": [len(f2py & current), len(f2py)],
    }
    if prior:
        changed = []
        for f, t in sorted(prior - current):
            x, y = (data[k]["files"].get(f, {}) for k in ("port", "wheel"))
            assert x.keys() == y.keys() and x and "" not in x
            a, b = (side.get(t, ["uncollected", None]) for side in (x, y))
            assert a[0] == b[0] and a[2:] == b[2:] and a[0] in ("uncollected", "skipped", "xfailed")
            changed.append(dict(test=f + "::" + t, status=a[0], reason=a[2:]))
        assert not (prior & wins["wheel"]) - current
        report.update(gained=len(current - prior), changed=changed,
                      previous_and_wheel=len(prior & wins["wheel"]), lost_against_both=0)
    if "previous_and_wheel" in report:
        print("Kept previous wheel passes",name,report["previous_and_wheel"])
    print("NumPy", name, report["regular"], report["including_xpass"], report["f2py"],
          report.get("gained"), len(report.get("changed", [])))
    if name.partition("-")[0].isdigit():
        run_id, original = name.split("-", 1)
        baseline_path = RESULT / f"earlier/numpy/{original}.tsv"
        if baseline_path.exists():
            with baseline_path.open() as stream:
                initial = {row["Test"]: row for row in csv.DictReader(stream, delimiter="\t")}
            rerun = {"wheel": [], "port": []}
            now = {"::".join(pair): pair for pair in set().union(*kinds.values())}
            for test in sorted(set(initial) | set(now)):
                for which, rows in rerun.items():
                    then = initial.get(test, {}).get(which, "missing")
                    key = now.get(test)
                    this = kinds[which].get(key, "missing")
                    if then != this:
                        message = None
                        if key is not None and key in kinds[which]:
                            info = data[which]["files"][key[0]][key[1]]
                            message = info[2] if len(info) > 2 else None
                        rows.append(dict(id=test, before=then, after=this, reason=message))
            for which, rows in rerun.items():
                print("Environment change", name, which, len(rows),
                      Counter(r["id"].split("::", 1)[0] for r in rows).most_common(8))
                for entry in [r for r in rows if "_simd" not in r["id"]][:5]:
                    print("Environment example", name, which, str(entry)[:300])
            dump(f"numpy/{name}-cross-host.tsv", tsv(
                [["Build", "ID", "Earlier runner", "Later runner", "Later reason"]]
                + [[which, *entry.values()] for which, rows in rerun.items() for entry in rows]
            ))
    dump(f"numpy/{name}.json", report)
    dump(f"numpy/{name}.tsv", tsv(table))


def numpy_suites(desc, files, workflow):
    def get(archive, path):
        with fetch(desc, files, archive) as z:
            return z.read(path)
    n = desc["html_url"].split("/")[-1]
    prefix = "" if n in ("52227940657", "52227974814") else (n + "-")
    if workflow == "ci":
        numpy_check(prefix + "linux", get("numpy-reference", "reference.json.xz"),
                    get("numpy-outcomes", "numpy-tests.json"),
                    get("previous-outcomes", "numpy-tests.json"))
        with fetch(desc, files, "native-suite") as z:
            numpy_check(prefix + "linux-as-numpy", z.read("native-reference.json.xz"),
                        z.read("native-outcomes.json"))
    else:
        for os_name in ("macos-latest", "windows-latest", "ubuntu-24.04-arm"):
            with fetch(desc, files, "outcomes-" + os_name) as z:
                numpy_check(prefix + os_name, z.read("reference.json.xz"), z.read("numpy-tests.json"),
                            z.read("previous/build/numpy-tests.json"))


def full_differences(source, directory, rows, examples):
    """Include the full byte strings in the comparison, even for abbreviated logs."""
    by_topic = defaultdict(dict)
    for topic, i, kind, operation, fields in rows:
        if kind == "different":
            by_topic[topic][i] = (operation, fields)
    for topic, wanted in sorted(by_topic.items()):
        area, file = topic.split("/")
        old = source / f"crates/{area}/tests/golden/{file}.jsonl.gz"
        new = directory / f"records/{area}.{file}.jsonl.gz"
        names = {}
        selected = {golden.input_key(v): deque() for i, v in enumerate(golden.rows(old, names))
                    if i in wanted}
        for record in golden.rows(new, names):
            key = golden.input_key(record)
            if key in selected:
                selected[key].append(record)
        for i, before in enumerate(golden.rows(old, names)):
            key = golden.input_key(before)
            if key not in selected:
                continue
            after = selected[key].popleft()
            if i not in wanted:
                continue
            op, changes = wanted[i]
            assert op == before["op"] and golden.fields(before, after) == changes
            tags, absolute, scaled = classify(before, after, changes)
            if topic.startswith("core/nditer_"):
                # Keep the byte differences. Independently check which text varied.
                def sizes(record):
                    return re.sub(r"((?:Iterator|BufferData) SizeOf:\s*)[0-9]+", r"\1#", golden.dump(record))
                if sizes(before) == sizes(after):
                    tags = "iterator allocation sizes"
            if ("exception" in tags or "nonfinite" in tags or "warning" in tags or tags == "modified buffer"
                    or (scaled is not None and scaled > 1e-5)):
                examples.append({"topic": topic, "row": i, "kinds": tags, "expected": before, "observed": after})
            yield (topic, i), [op, ",".join(changes), digest(golden.dump(before).encode()),
                               digest(golden.dump(after).encode()), tags, absolute, scaled]


def replay(desc, files):
    source = TEMP / "corpus"
    golden.prepare(source)
    counts = golden.inventory(source)
    comparisons = {}
    selections = {}
    kernels = {}
    for label, artifact in [("port", "replay"), ("wheel", "reference-replay")]:
        directory = TEMP / label
        (directory / "records").mkdir(parents=True, exist_ok=True)
        with fetch(desc, files, artifact) as z:
            summary = json.loads(z.read("summary.json"))
            rows = gzip.decompress(z.read("differences.jsonl.gz"))
            for topic in counts:
                name = "records/" + topic.replace("/", ".") + ".jsonl.gz"
                (directory / name).write_bytes(z.read(name))
        assert summary["count"] == 855978 and len(summary["topics"]) == 310
        assert len(summary["runs"]) == 147
        assert all(d["returncode"] == 0 for d in summary["runs"].values())
        assert summary["revision"] == golden.REVISION
        assert not (summary["totals"].keys() - {
            "match", "different", "kernel_match", "kernel_difference", "unpaired_outputs"
        })
        golden.compare(source, directory, counts, summary["runs"])
        recalculated = json.loads((directory / "summary.json").read_bytes())
        for k in ("count", "coverage", "topics", "totals"):
            assert recalculated[k] == summary[k]
        with gzip.open(directory / "differences.jsonl.gz") as stream:
            assert stream.read() == rows
        dump(f"replay/{label}.json", summary)
        dump(f"replay/{label}.jsonl", rows)
        examples = []
        entries = [json.loads(s) for s in rows.splitlines()]
        comparisons[label] = dict(full_differences(source, directory, entries, examples))
        selections[label] = {(x["topic"], x["row"]): x for x in examples}
        kernels[label] = [(topic, i, op, flags["same_position"] if "same_position" in flags else {})
                          for topic, i, kind, op, flags in entries if kind == "kernel_difference"]
        assert len(kernels[label]) == summary["totals"].get("kernel_difference", 0)
        assert sum(summary["totals"].get(k, 0) for k in
                   ("match", "different", "kernel_match", "kernel_difference")) == 855978
        dump(f"replay/{label}-inspection.jsonl", b"".join(
            (golden.dump(row) + "\n").encode() for row in examples
        ))
        if label == "port":
            for row in examples:
                if row["kinds"] == "warning":
                    continue
                current = row["expected"]
                op = current["op"]
                before, after = row["expected"], row["observed"]
                def brief(obj):
                    return obj["err"] if "err" in obj else obj.get("ok")
                print("Example", row["topic"], row["row"], op,
                      golden.dump(current["args"])[:140], str(brief(before))[:55], str(brief(after))[:55])
        assert len(comparisons[label]) == summary["totals"]["different"]
    lines = [["Topic", "Row", "Op", "Fields", "Recording SHA256", "Port SHA256", "Wheel SHA256"]]
    details = [["Topic", "Row", "Op", "Implementation", "Kinds", "Max absolute", "Max scaled"]]
    totals = defaultdict(Counter)
    review = defaultdict(Counter)
    for key in sorted(set().union(*comparisons.values())):
        info = comparisons["port"].get(key) or comparisons["wheel"][key]
        for label, subset in comparisons.items():
            if key not in subset:
                continue
            assert subset[key][2] == info[2]
            fields = subset[key]
            details.append([*key, fields[0], label, *fields[4:]])
            if label == "port":
                category = fields[4]
                if fields[6] is not None and fields[6] > 1e-5:
                    category += " (>1e-5 scaled)"
                totals[key[0]][category] += 1
                if ("nonfinite" in category or "exception" in category or "scaled" in category
                        or "other" in category or category == "modified buffer"):
                    review[category][fields[0]] += 1
        lines.append([*key, *info[:3], *(
            subset[key][3] if key in subset else info[2] for subset in comparisons.values()
        )])
    differences = []
    for key, entry in selections["port"].items():
        if key in comparisons["wheel"] and comparisons["wheel"][key][3] == comparisons["port"][key][3]:
            continue
        before, after = entry["expected"], entry["observed"]
        tag = entry["kinds"]
        if "warning" in tag or "exception" in tag:
            print("Flag change", *key, before["op"], str(before.get("kw", {}))[:100],
                  str(before.get("warn"))[:150], str(after.get("warn"))[:150],
                  str(before.get("err"))[:120], str(after.get("err"))[:120])
        if key in comparisons["wheel"]:
            assert key in selections["wheel"]
            entry = dict(entry, wheel=selections["wheel"][key]["observed"])
        differences.append(entry)
    dump("replay/unshared-inspection.jsonl", b"".join(
        (golden.dump(row) + "\n").encode() for row in differences
    ))
    kt = [["Implementation", "Topic", "Row", "Operation", "Fields compared at the same position"]]
    groups = Counter()
    for label, entries in kernels.items():
        for topic, i, op, fields in entries:
            kt.append([label, topic, i, op, ",".join(fields)])
            groups[label, topic] += 1
            if topic.startswith("core/"):
                print("Core vector", label, topic, i, op, str(fields)[:350])
    for (label, topic), count in sorted(groups.items()):
        print("Vector totals", label, topic, count)
    dump("replay/kernels.tsv", tsv(kt))
    dump("replay/ordinary.tsv", tsv(lines))
    dump("replay/descriptions.tsv", tsv(details))
    dump("replay/topics.json", totals)
    for topic, stats in totals.items():
        print("replay", topic, dict(stats))
    print("replay across topics", sum(totals.values(), Counter()))
    for tag, count in sorted(review.items()):
        print("inspect", tag, dict(count))
    dump("replay/inspection.json", review)
    changes = sum(x[-1] == x[-2] for x in lines[1:])
    print("Identical complete changes to recorded calls", changes)
    dump("replay/checks.json", {
        "equal_complete_ordinary_changes": changes,
        "port_by_category": sum(totals.values(), Counter()),
        "strict_totals": {
            key: json.loads((RESULT / f"replay/{key}.json").read_bytes())["totals"]
            for key in comparisons
        },
    })


def history():
    """Retain the earlier source identity. Read only checksum-verified data tables."""
    if "history" not in PLAN:
        return None
    config = PLAN["history"]
    n = config["run"]
    base = api(f"runs/{n}")
    assert base["head_repository"]["full_name"] == SLUG and base["head_branch"] == "capi/verification"
    assert base["status"] == "completed" and base["conclusion"] == "success"
    assert base["path"] == ".github/workflows/verify-results.yml"
    desc = {"head_sha": base["head_sha"], "archives": {}, "html_url": base["html_url"]}
    files = api(f"runs/{n}/artifacts")["artifacts"]
    z = fetch(desc, files, "compatibility-evidence")
    archive = desc["archives"]["compatibility-evidence"]
    assert [archive["id"], archive["digest"]] == [config["id"], config["sha256"]]
    inventory = {}
    for line in z.read("SHA256SUMS").decode().splitlines():
        sha, name = line.split("  ", 1)
        assert digest(z.read(name)) == sha and name not in inventory
        inventory[name] = sha
    assert {n for n in z.namelist() if not n.endswith("/")} == set(inventory) | {"SHA256SUMS"}
    desc["files_verified"] = len(inventory)
    print("Earlier report", desc)
    dump("earlier/source.json", desc)
    for file in ("linux", "linux-as-numpy", "macos-latest", "windows-latest", "ubuntu-24.04-arm"):
        path = f"numpy/{file}.tsv"
        dump("earlier/" + path, z.read(path))
    return z


def parse_tables(data):
    out = {"reference": {}, "port": {}}
    rows = csv.reader(io.StringIO(data.decode()), delimiter="\t")
    assert next(rows) == ["Group", "NumPy", "Port", "Test ID", "Port ID if different"]
    for group, a, b, aid, bid in rows:
        for side, ident, status in (("reference", aid, a), ("port", bid or aid, b)):
            if status == "missing":
                continue
            assert ident not in out[side]
            out[side][ident] = status
    return out


def compare_installations(records):
    """Cross-check single-environment discovery against the component runs."""
    groups = {"ubuntu-24.04": "Linux x86-64", "ubuntu-24.04-arm": "Linux Arm64",
              "macos-latest": "Hosted Mac managed"}
    totals = [["Host", "Package", "Mode", "Run", "Installed run", "Side", "IDs", "Installed IDs",
               "Changed status", "Only in component runner", "Only installed"]]
    changes = [["Host", "Package", "Mode", "Run", "Installed run", "Side", "ID",
                "Component or whole session", "Installed"]]

    def read(row):
        path = RESULT / ("tests/" + row["table_sha256"] + ".tsv")
        return parse_tables(path.read_bytes())

    for installed in records:
        if installed["workflow"] != "installed":
            continue
        host, pkg = installed["system"], installed["package"]
        extras = installed.get("extended", False)
        label = groups[host] + (" + extras" if extras else "")
        selected = [r for r in records if r["workflow"] == "downstream"
                    and r["label"] == label and r["package"] == pkg]
        assert len(selected) == (2 if pkg == "pandas" and not extras else 1)
        now = read(installed)
        for row in selected:
            old = read(row)
            mode = "whole" if row.get("single") else "components"
            for side in RECORD:
                a, b = old[side], now[side]
                key = [label, pkg, mode, row["id"], installed["id"], side]
                shared = sum(1 for n in a.keys() & b.keys() if a[n] != b[n])
                values = [len(a), len(b), shared, len(a.keys() - b.keys()), len(b.keys() - a.keys())]
                print("Entry points", *key, *values)
                totals.append([*key, *values])
                changed = Counter()
                for ident in sorted(a.keys() | b.keys()):
                    if a.get(ident) != b.get(ident):
                        before, after = a.get(ident, "missing"), b.get(ident, "missing")
                        changes.append([*key, ident, before, after])
                        changed[ident.split("[", 1)[0], before, after] += 1
                if changed:
                    print("Discovery", *key, changed.most_common(8))
    dump("discovery/totals.tsv", tsv(totals))
    dump("discovery/changes.tsv", tsv(changes))


def compare_history(records, z):
    if z is None:
        return
    previous = json.loads(z.read("workflows.json"))
    rows = [["Profile", "Package", "Mode", "Earlier run", "Current run", "Build",
             "Earlier IDs", "Current IDs", "Classifications changed", "Earlier passes lost",
             "Earlier Wheel SHA", "New Wheel SHA"]]
    changes = [["Earlier run", "Current run", "Host", "Package", "Mode", "Build", "ID", "Earlier", "Current"]]

    for row in records:
        if "earlier" not in row:
            continue
        n, m = row["earlier"], row["id"]
        host = row.get("system", "")
        pkg = row["package"]
        mode = ("installed" if row["workflow"] == "installed" else
                "whole" if row.get("single") else "grouped")
        sub = host + "/" if host else ""
        if row.get("additional"):
            n = row["earlier_whole"]
        assert previous[str(n)]["sources"] == sources(PLAN["history"]["source"])
        add = "whole/" if row.get("additional") and row.get("previous_in_same_workflow") else ""
        old = json.loads(z.read(f"pairs/{n}/{sub}{pkg}/{add}outcomes.json"))
        assert old["package"] == pkg and old["targets"] == row["targets"]
        earlier_sha, current_sha = old["table_sha256"], row["table_sha256"]
        left_data = z.read("tests/" + earlier_sha + ".tsv")
        assert digest(left_data) == earlier_sha
        right_data = (RESULT / ("tests/" + current_sha + ".tsv")).read_bytes()
        assert digest(right_data) == current_sha
        left = parse_tables(left_data)
        right = parse_tables(right_data)
        for side in RECORD:
            old_ids, new_ids = left[side], right[side]
            modified = 0
            losses = 0
            for test in sorted(set(old_ids) | set(new_ids)):
                a = old_ids.get(test, "missing")
                b = new_ids.get(test, "missing")
                if a == b:
                    continue
                modified += 1
                losses += int(a in POSITIVE and b not in POSITIVE)
                changes.append([n, m, host, pkg, mode, side, test, a, b])
            print("History", n, m, row["label"], pkg, mode, side, len(old_ids), len(new_ids),
                  "changed", modified, "lost", losses)
            rows.append([row["label"], pkg, mode, n, m, side, len(old_ids), len(new_ids),
                         modified, losses, old["reference_sha256"], row["reference_sha256"]])
    dump("earlier/comparisons.tsv", tsv(rows))
    dump("earlier/changes.tsv", tsv(changes))


def control_series(z, desc, item):
    """Read all nine sessions for each profile without trusting the summary."""
    installed = item["workflow"] == "whole-mac"
    tornado = item["workflow"] == "mac-tornado"
    complete = installed or tornado
    key = "matplotlib.all" if complete else "scipy.signal"
    expected = (sorted(itertools.chain.from_iterable(PLAN["components"]["matplotlib"].values()))
                if complete else PLAN["components"]["scipy"][key])
    profiles = [""] if installed else ["extended"] if tornado else ["standard","extended"]
    runtimes = ["left", "right", "port"]
    changed_any = False
    desc["controls"] = []
    for profile in profiles:
        root = profile + "/" if profile else ""
        name = profile or "standard"
        mode = item["workflow"] + "/" + name
        files = [z.read((profile + "-" if profile else "") + build + ".txt") for build in runtimes]
        assert files[0] == files[1] == files[2]
        dump(f"controls/{mode}/packages.txt", files[0])
        columns = []
        tests = {}
        identities = defaultdict(set)
        env = None
        wheel = None
        rows = [["Round", "Position", "Runtime", "PASS", "XPASS", "SKIP", "XFAIL", "FAIL"]]
        for i in range(3):
            for j, runtime in enumerate(runtimes[i:] + runtimes[:i]):
                tag = f"{i+1}-{j+1}-{runtime}"
                columns.append([tag, i, runtime])
                side = "port" if runtime == "port" else "reference"
                data = json.loads(z.read(f"{root}{tag}/{side}/{key}.json"))
                assert data["implementation"] == side
                assert data["group"] == key and sorted(data["targets"]) == expected
                assert data["attempts"] == 1
                if env is None:
                    env = data["environment"]
                assert env == data["environment"] and env["isolated"]
                assert env["python"].startswith("3.13.18 ")
                assert all(env["packages"][pkg] == v for pkg,v in VERSIONS.items())
                if tornado:
                    assert set(env["wheel_code"]) == {"numpy", "matplotlib"}
                    assert "tornado" in {p.lower() for p in env["packages"]}
                elif installed:
                    assert env["mode"] == "installed" and env["test_modules"] == 101
                    assert set(env["wheel_code"]) == {"matplotlib"}
                    if side == "reference":
                        if wheel is None:
                            wheel = data["numpy_record"]
                        assert wheel == data["numpy_record"] and wheel["files"] > 0
                    else:
                        assert data["numpy_record"] is None
                else:
                    assert set(env["wheel_code"]) == {"numpy", "scipy"}
                    assert ("numba" in {p.lower() for p in env["packages"]}) == (name == "extended")
                identities[side].add(data["numpy_sha256"])
                current = data["tests"]
                assert len(current) > (10000 if complete else 1000)
                counts = Counter(v[0] for v in current.values())
                assert not set(counts) - NORMAL
                tests[i,runtime] = current
                rows.append([i+1,j+1,runtime,*(counts[k] for k in ("passed","xpassed","skipped","xfailed","failed"))])
        assert len(identities["reference"]) == len(identities["port"]) == 1
        assert not (identities["reference"] & identities["port"])
        signals = ("other_signal_before_sigint" if complete else "test_sepfir2d_strided_3")
        test_names = sorted(set().union(*(r.keys() for r in tests.values())))
        raw = [["Test ID", *(col[0] for col in columns)]]
        observations = {}
        varying = []
        facts = {}
        pairs = []
        for ident in test_names:
            group = {r: [tests[i,r].get(ident,["missing"])[0] for i in range(3)] for r in runtimes}
            values = [group[r][i] for _,i,r in columns]
            raw.append([ident, *values])
            if len(set(values)) != 1:
                varying.append(ident)
            if len(set(values)) != 1 or signals in ident:
                observations[ident] = group
                facts[ident] = [tests[i,r].get(ident, ["missing"]) for _,i,r in columns]
        assert any(signals in ident for ident in observations)
        for i in range(3):
            for a,b in itertools.combinations(runtimes,2):
                changes = {}
                for ident, series in observations.items():
                    x,y = series[a][i], series[b][i]
                    if x != y:
                        changes[ident] = [x,y]
                if changes:
                    changed_any = True
                pairs.append([i+1, a, b, changes])
        summary = {"test_ids":len(test_names),"columns":columns,"observations":observations,"pairs":pairs}
        assert json.loads(z.read(root+"summary.json")) == summary
        same = sum(1 for _,a,b,ch in pairs if a == "left" and b == "right" and ch)
        mixed = sum(1 for _,a,b,ch in pairs if b == "port" and ch)
        meta = {"label":item["label"], "profile":name, "path":"controls/"+mode, "ids":len(test_names),
                "varied":len(varying),"between_wheels":same,"versus_port":mixed}
        print("Independent controls", meta)
        for ident in varying:
            print("Variation", name, ident, observations[ident])
        desc["controls"].append(meta)
        dump(f"controls/{mode}/all.tsv", tsv(raw))
        dump(f"controls/{mode}/totals.tsv", tsv(rows))
        dump(f"controls/{mode}/details.json", {"summary":summary,"varied":varying,
              "details":facts,"wheel":wheel,"environment":env,
              "identities":{k:sorted(v) for k,v in identities.items()}})
    assert (desc["conclusion"] == "failure") == changed_any



def logged_controls(desc, item):
    """Check the surviving log, without implying that the full per-ID artifact exists."""
    import ast
    assert item["workflow"]=="whole-mac"
    assert desc["conclusion"]=="failure" and len(desc["jobs"])==1
    job, = desc["jobs"]
    jid = int(job["url"].split("/")[-1])
    assert jid == item["logged"]
    log = api(f"jobs/{jid}/logs",binary=True)
    job["log_sha256"] = digest(log)
    text = log.decode(errors="replace").replace("\r\n","\n")
    text = re.sub(r"(?m)^\ufeff?\d{4}-\d\d-\d\dT\d\d:\d\d:[0-9.]+Z ", "", text)
    error = "Failed to CreateArtifact: Unable to make request: ENOTFOUND"
    assert error in text and "Observed changes in one or more pairs." in text
    names = ["left","right","port"]
    actual = re.findall(r"^(\d-\d-\w+) Counter\((\{.*\})\) ([\d.]+)$",text,re.M)
    assert len(actual)==9
    seen = {}
    columns = []
    rows = [["Round","Position","Runtime","PASS","XPASS","SKIP","XFAIL","FAIL"]]
    for k,(label,counts,seconds) in enumerate(actual):
        i,j=divmod(k,3)
        name = names[(i+j)%3]
        assert label==f"{i+1}-{j+1}-{name}"
        columns.append([label,i,name])
        counter = Counter(ast.literal_eval(counts))
        assert not (counter.keys()-NORMAL) and sum(counter.values()) == 10477
        assert float(seconds)>0
        seen[i,name] = counter
        rows.append([i+1,j+1,name,*(counter[k] for k in ("passed","xpassed","skipped","xfailed","failed"))])
    observations = {}
    for ident,body in re.findall(r"^Observed (.+?) (\{'left': .*\})$",text,re.M):
        assert ident not in observations
        record = ast.literal_eval(body)
        assert sorted(record)==sorted(names) and all(len(v)==3 for v in record.values())
        observations[ident]=record
    assert observations
    varying = []
    raw = [["Test ID", *(col[0] for col in columns)]]
    for ident,group in observations.items():
        values = [group[name][i] for _,i,name in columns]
        raw.append([ident,*values])
        if len(set(values))>1:
            varying.append(ident)
        for _,i,name in columns:
            outcome = group[name][i]
            assert seen[i,name][outcome]>0
            seen[i,name][outcome]-=1
    assert all(c==seen[0,"left"] for c in seen.values())
    assert len(varying)==1 and "::test_other_signal_before_sigint[show-" in varying[0]
    printed=re.findall(r"^Pair (\d) (\w+) (\w+) (\d+) changes$",text,re.M)
    assert len(printed)==9
    pairs = []
    for i in range(3):
        for a,b in itertools.combinations(names,2):
            changes={k:[v[a][i],v[b][i]] for k,v in observations.items() if v[a][i]!=v[b][i]}
            assert printed[len(pairs)]==(str(i+1),a,b,str(len(changes)))
            pairs.append([i+1,a,b,changes])
    same = sum(1 for _,a,b,ch in pairs if a == "left" and b == "right" and ch)
    mixed = sum(1 for _,a,b,ch in pairs if b=="port" and ch)
    assert f"9 complete sessions, 10477 test IDs, {same+mixed} pairs with changes" in text
    root = "controls/whole-mac/standard"
    meta = dict(label=item["label"], profile="standard", path=root, ids=10477,
                varied=len(varying), between_wheels=same, versus_port=mixed, log_only=True)
    print("Independent controls",meta)
    for ident in varying:
        print("Variation","standard",ident,observations[ident])
    desc["controls"] = [meta]
    dump(root+"/observed.tsv",tsv(raw))
    dump(root+"/totals.tsv",tsv(rows))
    dump(root+"/details.json",dict(source=job,upload_failure=error,columns=columns,
        observations=observations,pairs=pairs,varied=varying,
        limit="Only console observations and counts survived the artifact upload failure."))


def direct_signal(z, desc, item):
    """Verify the independent pytest command, which loads no project plugin."""
    import xml.etree.ElementTree as ET
    runtimes = ["left","right","port"]
    changed_any = False
    desc["controls"] = []
    for name in ("standard","extended"):
        prefix = "" if name == "standard" else "extended-"
        root = name + "/"
        sample = item["workflow"] == "native-events"
        plotting = item["workflow"] in ("mpl-cli","native-events")
        mode = item["workflow"] + "/" + str(item["id"]) + "/" + name
        lists = [z.read(prefix+r+".txt") for r in runtimes]
        assert lists[0] == lists[1] == lists[2]
        assert b"scipy==1.18.1" in lists[0] and b"numpy==2.5.3" in lists[0]
        assert b"matplotlib==3.11.2" in lists[0]
        extra = b"tornado==" if plotting else b"numba=="
        assert (extra in lists[0]) == (name == "extended")
        dump(f"controls/{mode}/packages.txt", lists[0])
        columns = []
        tests = {}
        identities = defaultdict(set)
        rows = [["Round","Position","Runtime","PASS","XPASS","SKIP","XFAIL","FAIL"]]
        wheel = None
        testspec = "matplotlib.tests mpl_toolkits.axes_grid1.tests mpl_toolkits.axisartist.tests mpl_toolkits.mplot3d.tests" if plotting else "scipy.signal"
        if sample:
            testspec = "matplotlib.tests.test_backends_interactive::test_other_signal_before_sigint"
            if item.get("initial_parser"):
                assert root+"summary.json" not in z.namelist()
            else:
                signals_report = json.loads(z.read(root+"summary.json"))
                assert len(signals_report)==9
        env = {"invocation":"python -I -B -m pytest --pyargs " + testspec}
        statuses = {"PASSED":"passed","FAILED":"failed","SKIPPED":"skipped","XPASS":"xpassed",
                    "XFAIL":"xfailed"}
        for i in range(3):
            for j,runtime in enumerate(runtimes[i:]+runtimes[:i]):
                tag = f"{i+1}-{j+1}-{runtime}"
                columns.append([tag,i,runtime])
                base = root + tag
                before = z.read(base+"-before.json")
                assert before == z.read(base+"-after.json")
                dist, key = json.loads(before)
                if plotting:
                    for pkg in ("matplotlib","mpl_toolkits/axes_grid1","mpl_toolkits/axisartist","mpl_toolkits/mplot3d"):
                        assert any(name.startswith(pkg+"/tests/test_") for name in dist)
                else:
                    assert len(dist)>500 and "scipy/signal/tests/test_bsplines.py" in dist
                identity = {"files":len(dist), "digest":digest(json.dumps(dist,sort_keys=True).encode())}
                if wheel is None:
                    wheel = identity
                assert wheel == identity
                identities["reference" if runtime != "port" else "port"].add(key)
                log = z.read(base+".log").decode(errors="replace")
                current = {}
                provenance = []
                for line in log.splitlines():
                    m = re.fullmatch(r"((?:.*?\.py)?::.*?)\s+(PASSED|FAILED|XPASS|XFAIL|SKIPPED|ERROR)(?:\s+.*)?",line.rstrip())
                    if not m or m[1].startswith(("XPASS ","XFAIL ","FAILED ","ERROR ")):
                        continue
                    original = m[1]
                    # A verbose result may include another source path after the ID.
                    # Only strip the installation prefix from the path before '::'.
                    filename, params = original.split("::",1)
                    if not filename:
                        assert " <- " in params and "/site-packages/" in params
                        filename = params.rsplit(" <- ",1)[1]
                    filename = filename.split("/site-packages/")[-1]
                    node = filename+"::"+params.split(" <- ",1)[0]
                    if i==j==0 and len(current)<2:
                        print("Original CLI record",name,line[:460])
                    assert node not in current, (node,line)
                    current[node] = [statuses[m[2]]]
                    provenance.append([node,m[2],original])
                if item["workflow"]=="mpl-cli" and item.get("initial_parser"):
                    # Pytest records module-level skips in JUnit before the terminal node list.
                    # A long skip reason can also touch the end of a status word.
                    import ast
                    xml_cases=ET.fromstring(z.read(base+".xml")).findall(".//testcase")
                    modules=wrapped=0
                    for case in xml_cases:
                        mark=case.find("skipped")
                        if mark is None or mark.get("message")!="collection skipped": continue
                        assert not case.get("classname") and len(mark.text)<800
                        path,number,reason=ast.literal_eval(mark.text)
                        module_name=case.attrib["name"]
                        assert "/site-packages/" in path and path.endswith("/"+module_name+".py")
                        assert number>0 and reason.startswith("Skipped: ")
                        node=path.split("/site-packages/")[-1]+"::"+module_name
                        assert node not in current
                        current[node]=["skipped"]
                        provenance.append([node,"SKIPPED",mark.text])
                        modules+=1
                    for line in log.splitlines():
                        w=re.fullmatch(r"(\S+\.py::.+?) <- (\S+\.py) SKIPPED(\S.*?)\) \[\s*\d+%\]",line)
                        if not w:continue
                        node,path,end=w.groups()
                        case,=(c for c in xml_cases if c.get("name")==node.split("::",1)[1])
                        mark=case.find("skipped")
                        assert mark is not None and mark.get("type")=="pytest.skip"
                        assert mark.get("message").endswith(end) and "/site-packages/" in path
                        assert path.split("/site-packages/")[-1] in mark.text
                        assert node not in current
                        current[node]=["skipped"]
                        provenance.append([node,"SKIPPED",line])
                        wrapped+=1
                    assert (modules,wrapped)==(3,2),(base,modules,wrapped)
                dump(f"controls/{mode}/{tag}-raw.tsv",tsv([["Test ID","Status","Full console ID"],*provenance]))
                print("CLI and JUnit counts",name,tag,len(current),len(ET.fromstring(z.read(base+".xml")).findall(".//testcase")),Counter(v[0] for v in current.values()))
                counts = Counter(r[0] for r in current.values())
                xml = ET.fromstring(z.read(base+".xml"))
                cases = xml.findall(".//testcase")
                if sample:
                    assert len(cases)==len(current)>1
                    parsed = {k.split("::",1)[1]: next(s for s,o in statuses.items() if o==val[0]) for k,val in current.items()}
                    assert len(parsed)==32 and set(parsed)=={c.get("name") for c in cases}
                    assert all(k.startswith("matplotlib/tests/test_backends_interactive.py::") for k in current)
                    for c in cases:
                        status = parsed[c.get("name")]
                        skipped = c.find("skipped")
                        if skipped is not None:
                            assert status == ("XFAIL" if skipped.get("type")=="pytest.xfail" else "SKIPPED")
                        else:
                            assert status in ("XPASS","PASSED") and c.find("failure") is None
                    if item.get("initial_parser"):
                        original = {"all":parsed, "stack":base+".stack" in z.namelist(),
                                    "timed_out":{p:p in log for p in ("TimeoutExpired","proc.communicate(timeout=","proc.wait_for('SIGUSR1')")}}
                    else:
                        original = signals_report[tag]
                        assert original["all"] == parsed
                    event = {k:v[0] for k,v in current.items() if "MPLBACKEND=macosx-" in k}
                    assert len(event)==2
                    assert all("::test_other_signal_before_sigint[" in k for k in current)
                    seconds = json.loads(z.read(base+".waits"))
                    stack_path = base+".stack"
                    assert original["stack"] == (stack_path in z.namelist())
                    frames = []
                    if original["stack"]:
                        tree = z.read(stack_path)
                        dump(f"controls/{mode}/{tag}.stack.txt",tree)
                        main_thread = tree.decode(errors="replace").split("Thread_",2)[1]
                        assert all(p in main_thread for p in ("show  (in _macosx","NSApplication run","mach_msg2_trap"))
                        assert not any(p in main_thread for p in ("in _rust.", "in _multiarray_umath.", "rustynumpy_core::"))
                        frames = main_thread.splitlines()[:40]
                    main = "\n".join(frames[:25])
                    assert original["timed_out"] == {phrase: phrase in log for phrase in original["timed_out"]}
                    timed = original["timed_out"]["TimeoutExpired"]
                    status, = [s for k,s in event.items() if "sigint[show-" in k]
                    assert (status == "xfailed")==timed==bool(frames)
                    assert not timed or original["timed_out"]["proc.communicate(timeout="]
                    print("Event loop",name,tag,status,seconds,original["timed_out"],"stack",len(frames))
                    record = dict(seconds=seconds, statuses=event, stack=original["stack"],
                                  markers=original["timed_out"], first_lines=frames, profile=name, tag=tag,
                                  path=f"controls/{mode}/{tag}.stack.txt" if frames else None)
                    desc.setdefault("mac_events",[]).append(record)
                    if frames: print("Top frames",name,tag,main[:1250])
                else:
                    assert len(cases)==len(current)==(10477 if plotting else 15907)
                assert not xml.findall(".//error")
                assert len(xml.findall(".//failure"))==counts["failed"]
                assert len(xml.findall(".//skipped"))==counts["skipped"]+counts["xfailed"]
                assert int(z.read(base+".exit"))==int(counts["failed"]>0)
                log = z.read(base+".log").decode(errors="replace")
                for k,c in counts.items():
                    assert re.search(r"\b"+str(c)+" "+k+r"\b",log), (base,k,c)
                # Split only the node's file/class prefix. Parameters can include '::'.
                statuses_by_name = Counter((ident.split("::", 1)[1].split("[",1)[0].rsplit("::",1)[-1],v[0])
                                           for ident,v in current.items())
                xml_by_name = Counter()
                for case in cases:
                    fn = case.attrib["name"].split("[",1)[0]
                    if case.find('failure') is not None:
                        state = "failed"
                    elif (mark:=case.find("skipped")) is not None:
                        state = "xfailed" if mark.get("type")=="pytest.xfail" else "skipped"
                    else:
                        state = "passed"
                    xml_by_name[fn,state] += 1
                for (fn,state),count in statuses_by_name.items():
                    xml_by_name[fn,"passed" if state=="xpassed" else state] -= count
                assert not any(xml_by_name.values()), (base,xml_by_name.most_common(4))
                tests[i,runtime] = current
                rows.append([i+1,j+1,runtime,*(counts[k] for k in ("passed","xpassed","skipped","xfailed","failed"))])
        assert len(identities["reference"])==len(identities["port"])==1
        assert not (identities["reference"] & identities["port"])
        signals = "test_other_signal_before_sigint" if plotting else "test_sepfir2d_strided_3"
        test_names = sorted(set().union(*(r.keys() for r in tests.values())))
        raw = [["Test ID", *(col[0] for col in columns)]]
        observations = {}
        varying = []
        facts = {}
        pairs = []
        for ident in test_names:
            group = {r: [tests[i,r].get(ident,["missing"])[0] for i in range(3)] for r in runtimes}
            values = [group[r][i] for _,i,r in columns]
            raw.append([ident, *values])
            if len(set(values)) != 1:
                varying.append(ident)
            if len(set(values)) != 1 or signals in ident:
                observations[ident] = group
                facts[ident] = [tests[i,r].get(ident, ["missing"]) for _,i,r in columns]
        assert any(signals in ident for ident in observations)
        for i in range(3):
            for a,b in itertools.combinations(runtimes,2):
                changes = {}
                for ident, series in observations.items():
                    x,y = series[a][i], series[b][i]
                    if x != y:
                        changes[ident] = [x,y]
                if changes:
                    changed_any = True
                pairs.append([i+1, a, b, changes])
        summary = {"test_ids":len(test_names),"columns":columns,"observations":observations,"pairs":pairs}
        same = sum(1 for _,a,b,ch in pairs if a == "left" and b == "right" and ch)
        mixed = sum(1 for _,a,b,ch in pairs if b == "port" and ch)
        meta = {"label":item["label"], "profile":name, "path":"controls/"+mode, "ids":len(test_names),
                "varied":len(varying),"between_wheels":same,"versus_port":mixed}
        print("Independent controls", meta)
        for ident in varying:
            print("Variation", name, ident, observations[ident])
        desc["controls"].append(meta)
        dump(f"controls/{mode}/all.tsv", tsv(raw))
        dump(f"controls/{mode}/totals.tsv", tsv(rows))
        dump(f"controls/{mode}/details.json", {"summary":summary,"varied":varying,
              "details":facts,"wheel":wheel,"environment":env,
              "identities":{k:sorted(v) for k,v in identities.items()}})
        if not item.get("initial_parser") and not sample:
            report = json.loads(z.read(root+"summary.json"))
            assert report["ids"]==len(test_names) and len(report["columns"])==9
            assert sorted(report["changes"]) == sorted(varying)
            for ident,values in report["changes"].items():
                assert [statuses[x] if x!="ABSENT" else "missing" for x in values] == [
                    observations[ident][runtime][i] for _,i,runtime in columns
                ]
            rows_original = list(csv.reader(io.StringIO(z.read(root+"statuses.tsv").decode()),delimiter="\t"))
            assert [row[0] for row in rows_original] == [row[0] for row in raw]
            assert rows_original[0] == raw[0]
            for a,b in zip(rows_original[1:],raw[1:],strict=True):
                assert [statuses[x] if x!="ABSENT" else "missing" for x in a[1:]]==b[1:]
    if item.get("initial_parser"):
        # A pytest node ID can have the source path after it, or lack a filename altogether.
        # Check the original logs against JUnit instead and retain the failed workflow.
        assert desc["conclusion"] == "failure"
        desc["comparison_rebuilt_from_xml_and_console"] = True
        desc["recovered_scope"] = item["label"]
    else:
        assert (desc["conclusion"]=="failure")==changed_any
    desc["recomputed_changes"] = changed_any
    print("Rebuilt every CLI result. Original workflow status:", desc["conclusion"])


def native_source(spec, files):
    """Check exactly which input files came from the diagnostic checkout."""
    rid = spec["run"]
    run = api(f"runs/{rid}")
    assert run["head_repository"]["full_name"] == SLUG
    assert run["head_branch"] == "capi/verification"
    assert run["run_attempt"] == 1 and run["status"] == "completed"
    assert run["head_sha"] == spec["revision"]
    assert run["path"] == ".github/workflows/" + spec["workflow"] + ".yml"
    revision = run["head_sha"]

    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    workflow = git("show", revision+":"+run["path"])
    ref = re.findall(r"^          ref: ([a-f0-9]{40})\n          path: code$", workflow, re.M)
    assert ref == [spec["base"]]
    if spec["workflow"] == "apple-products":
        paths = list(sources(CODE)) + ["tests/capi"]
    else:
        # This probe builds standalone static archives and a C consumer.
        paths = ["crates/rnp-random", "crates/rnp-math", "tools/vendor_numpy.py",
                 "tests/capi/libraries.c", "tests/capi/development.py", "third_party"]
    changed = set(git("diff", "--name-only", spec["base"], CODE, "--", *paths).splitlines())
    assert changed == set(files), (rid, changed)
    jobs = api(f"runs/{rid}/jobs?per_page=100")["jobs"]
    assert len(jobs) == spec["count"]
    checks = {}
    for job in jobs:
        assert job["head_sha"] == revision
        log = api("jobs/"+str(job["id"])+"/logs", binary=True).decode(errors="replace")
        if spec["workflow"] == "apple-products" and spec.get("portable"):
            assert job["conclusion"] == "success"
            assert "cp -R ../diagnostic/candidate/engine/crates/. crates/" in workflow
            assert "cargo +stable test --workspace --exclude rustynumpy-python --no-fail-fast" in workflow
            assert "test ma_fuzz::case_58 ... ok" in log and "361 passed; 0 failed" in log
            assert " ... FAILED" not in log
            assert set(git("ls-tree","-r","--name-only",revision,"candidate/engine").splitlines()) == set(files.values())
            for path,candidate in files.items():
                blob = git("rev-parse", CODE+":"+path)
                assert blob == git("rev-parse", revision+":"+candidate)
                checks[path] = blob
        elif spec["workflow"] == "apple-products":
            for path in files:
                blob = git("rev-parse", CODE+":"+path)
                end = "#end " + path.split("/")[-1]
                assert re.search(re.escape(end)+r"\r?\n\S+ "+blob+r"\r?$",log,re.M), (end,blob)
                checks[path] = blob
        else:
            for path, candidate in files.items():
                blob = git("rev-parse", CODE+":"+path)
                assert blob == git("rev-parse", revision+":"+candidate)
                checks[path] = blob
                if path.endswith(".rs"):
                    assert blob in log
            assert "reference static symbols [70, 194] sample lines 501" in log
            assert "port static symbols [70, 194] sample lines 501" in log
        assert all(step["conclusion"] == "success" for step in job["steps"] if step["name"] == "Prepare and format the candidate")
    archives = api(f"runs/{rid}/artifacts?per_page=100")["artifacts"]
    return dict(head_sha=revision, html_url=run["html_url"], conclusion=run["conclusion"],
                base=spec["base"], code=CODE, source_blobs=checks,
                jobs={job["html_url"]:job["conclusion"] for job in jobs}, archives={}), archives


def native_random(spec):
    files = {"crates/rnp-random/src/"+name: "candidate/random/"+name for name in
             ["capi.rs","cmath.rs","distributions.rs","hypergeometric.rs"]}
    files["tests/capi/libraries.c"] = "candidate/c-libraries.c"
    desc, archives = native_source(spec, files)
    comparisons = []
    for platform in ["ubuntu-24.04", "ubuntu-24.04-arm", "macos-latest"]:
        with fetch(desc, archives, "random-exports-"+platform) as z:
            for profile,expected in (("random-report",34952),("random-extra",278664)):
                left = z.read(profile+"/reference.txt")
                right = z.read(profile+"/port.txt")
                assert left == right
                assert json.loads(z.read(profile+"/differences.json")) == []
                rows = Counter()
                for line in io.BytesIO(left):
                    name, state, count, buf, value = line.decode().split()
                    assert len(state)==16 and count.isdecimal() and buf.isdecimal()
                    rows[name]+=1
                assert len(rows)==70 and sum(rows.values())==expected
                dump(f"native/{platform}-{profile}.tsv", tsv([["Function","Rows"],*sorted(rows.items())]))
                comparisons.append(dict(platform=platform,profile=profile,rows=expected,
                                        symbols=len(rows),sha256=digest(left)))
    desc["samples"] = comparisons
    dump("native/random.json", desc)
    print("Verified native draws", desc["conclusion"], sum(x["rows"] for x in comparisons))
    return desc


def native_products(spec):
    if spec.get("portable"):
        files = {path:"candidate/engine/"+path for path in (
            "crates/rustynumpy-core/src/loops/matmul/mod.rs",
            "crates/rustynumpy-core/src/cpu.rs","crates/rustynumpy-python/src/module.rs")}
    else:
        files = {f"crates/rustynumpy-core/src/loops/matmul/{f}.rs":None for f in ["apple","mod"]}
    desc, archives = native_source(spec,files)
    with fetch(desc,archives,"arpack-start-vectors") as z:
        def read(key):
            return json.loads(z.read(key+".json"))
        assert z.read("left.txt")==z.read("right.txt")==z.read("port.txt")
        if spec.get("portable"):
            raw = z.read("left.inner")
            assert raw == z.read("port.inner")
            assert raw.count(b"{'INININ': 3375}") == 16
            assert raw.count(b"inf+nanj") >= 6
            assert "masked" in raw.decode()
            desc["nonfinite_inner"] = 16*3375
            dump("native/apple-inner.txt", raw)
        data = {}
        for name in ("left","port","right"):
            data[name] = read(name)
            log = z.read(name+".log")
            dump(f"native/arpack-{name}.log", log)
            assert "690 passed" in log.decode(errors="replace"),name
        first = data["left"]
        for key in ("sources","keywords","inputs","vectors","products"):
            assert data["right"][key] == first[key] == data["port"][key]
        assert len(first["vectors"]) == len(first["solutions"]) == 2048
        for other in ("right","port"):
            for x,y in zip(first["solutions"],data[other]["solutions"],strict=True):
                assert x[0]==y[0] and x[2:]==y[2:]
        desc["common_starts"] = len(first["vectors"])
        desc["explicit_residual_failures"] = sum(not r[0] for r in first["solutions"])
        desc["extra_unseeded_failures"] = {name:len(controls["original"]) for name,controls in data.items()}
        desc["failed_observations"] = {name:[x for x in controls["observed"] if x] for name,controls in data.items()}
        desc["test_files"] = first["sources"]
        for group,count in (("grid",50064),("exceptional",29952)):
            reference = read(group+"-left")
            port = read(group+"-port")
            assert reference == port and len(port) == count
            desc[group] = dict(count=count, reference_sha256=digest(z.read(group+"-left.json")),
                               port_sha256=digest(z.read(group+"-port.json")))
        left, port = read("eigs-left"),read("eigs-port")
        assert left["input"]==port["input"]
        assert len(left["outputs"])==65536
        examples = []
        for seed, (a,b) in enumerate(zip(left["outputs"],port["outputs"],strict=True)):
            assert a[:6] == b[:6],seed
            if not a[4] or not a[5]:
                examples.append([seed,a[4],a[5],a[6],b[6]])
        desc["solver_seeds"] = len(left["outputs"])
        desc["shared_solver_misses"] = examples
        dump("native/shared-residuals.tsv",tsv([["Seed","Values within tolerance","Vectors within tolerance",
                                                "NumPy ratio","Rust ratio"],*examples]))
    dump("native/apple-products.json",desc)
    print("Verified Apple products", desc["conclusion"],desc["solver_seeds"],len(examples),desc["extra_unseeded_failures"])
    return desc


def completed_log(desc, name, expected_failures=()):
    job, = (j for j in desc["jobs"] if j["name"] == name)
    assert job["conclusion"] == ("failure" if expected_failures else "success"), (name,job["failed_steps"])
    assert job["failed_steps"] == list(expected_failures), (name,job["failed_steps"])
    jid = int(job["url"].split("/")[-1])
    raw = api(f"jobs/{jid}/logs", binary=True)
    job["log_sha256"] = digest(raw)
    log = raw.decode(errors="replace")
    return re.sub(r"(?m)^\ufeff?\d{4}-\d\d-\d\dT\d\d:\d\d:[0-9.]+Z ", "", log.replace("\r\n","\n"))


def ci_counts(n, desc):
    rust = completed_log(desc, "Rust")
    results = re.findall(r"^test result: ok\. (\d+) passed; 0 failed; (\d+) ignored; \d+ measured; (\d+) filtered out;", rust, re.M)
    assert results and all(f == "0" for _,_,f in results)
    assert len(results) == len(re.findall(r"^test result: ", rust, re.M))
    suites = completed_log(desc, "NumPy's tests")
    differential, = re.findall(r"^(\d+) cases, 0 make a difference$", suites, re.M)
    memory, = re.findall(r"^(\d+) programs have passed, 0 have not\.$", suites, re.M)
    objects, = re.findall(r"^(\d+) objects, (\d+) known differences, 0 others$", suites, re.M)
    tools, = re.findall(r"^=+ (\d+) passed in .+s =+$", suites, re.M)
    c = completed_log(desc, "C, Cython and Fortran consumers")
    for line in ("Cython random signatures and distribution calls matched",
                 "Fortran array input and output passed",
                 "reference C layouts, iterators, memory, ufunc and DType checks passed",
                 "port C layouts, iterators, memory, ufunc and DType checks passed"):
        assert line in c.splitlines(), line
    result = dict(rust=sum(int(x[0]) for x in results), ignored=sum(int(x[1]) for x in results),
                  tools=int(tools), differential=int(differential), memory=int(memory),
                  objects=int(objects[0]),known_object_differences=int(objects[1]))
    desc["ci_counts"] = result
    dump(f"checks/{n}.json",result)
    print("CI counts", n, result)


def built_packages(n, desc, files):
    log = completed_log(desc, "Inspect the built packages")
    entries = re.findall(r"^([0-9a-f]{64})  (python|crates)/([-A-Za-z0-9_.]+)$", log, re.M)
    hashes = {p:f for f,_,p in entries}
    assert len(hashes)==len(entries)==23
    assert sum(p.endswith(".whl") for p in hashes)==12
    assert sum(p.endswith(".tar.gz") for p in hashes)==1
    assert sum(p.endswith(".crate") for p in hashes)==10
    by_name = {}
    for name in sorted(a["name"] for a in files if a["name"].startswith("python-") or a["name"]=="rust-crates"):
        with fetch(desc, files, name) as z:
            for member in z.namelist():
                if member.endswith("/"):
                    continue
                base = Path(member).name
                assert base not in by_name
                sha = digest(z.read(member))
                assert hashes[base] == sha
                by_name[base] = [name,sha]
    assert by_name.keys()==hashes.keys()
    desc["package_count"] = len(hashes)
    dump(f"builds/{n}.tsv", tsv([["File","Original artifact","SHA256"],
                                 *([k,*v] for k,v in sorted(by_name.items()))]))
    print("Matching package hashes",n,len(hashes))


def wheel_consumers(n, desc, files):
    assert desc["conclusion"] == "success"
    assert len(desc["jobs"]) == 4
    sources = []
    for system in ("ubuntu-24.04","ubuntu-24.04-arm","macos-latest","windows-latest"):
        name = f"consumers ({system})"
        output = completed_log(desc,name)
        assert "Finished without an upstream NumPy installation" in output
        assert "Native C and Cython callers matched 2560 draws on five bit generators" in output
        with fetch(desc,files,"native-consumers-"+system) as z:
            result = json.loads(z.read("native.json"))
        assert result["draws"]==2560 and result["runtime"]=="2.5.3"
        assert result["cpython"].startswith("3.13.")
        assert result["array"] == [[2*(7*i+j)+1 for j in (6,4,2,0)] for i in (3,2,1,0)]
        if system != "windows-latest":
            assert result["fortran"]
            assert "Compiled f2py extension matched the C extension on a strided input" in output
        dump(f"consumers/{system}.json",result)
        sources.append([system,result["cpython"],result["draws"],"yes" if "fortran" in result else "—"])
    desc["installed_consumer_results"] = sources
    print("Compiled against the four standalone wheels",n,sources)


def check_abi(n, desc, files):
    assert len(desc["jobs"])==9 and len(files)==9
    failures=0
    all_slots = None
    checks = []
    for host in ("macos-latest","ubuntu-24.04","ubuntu-24.04-arm"):
        for version in ("3.12","3.13","3.14"):
            label = f"abi-{host}-{version}"
            name = f"probes ({host}, {version})"
            job, = (j for j in desc["jobs"] if j["name"]==name)
            incomplete = job["conclusion"]=="failure"
            expected = ["Compile the existing C probes against both header trees",
                        "Compare reads from the complete function tables"] if incomplete else []
            log = completed_log(desc,name,expected)
            if incomplete:
                assert version=="3.14"
                assert log.count("    grow.resize(5)")==2
                assert log.count("ValueError: cannot resize an array that may be referenced by another object.")==2
                assert '    check(binary, "reference")' in log
                failures+=1
                dump(f"python-abi/{label}/incomplete.txt",log[log.index("Traceback (most recent call last):"):].encode())
            assert log.count("long double array and scalar checks passed")==2
            assert log.count("Agg canvas and PNG passed")==2
            if not incomplete:
                assert "reference C layouts, iterators, memory, ufunc and DType checks passed" in log
                assert "port C layouts, iterators, memory, ufunc and DType checks passed" in log
            with fetch(desc,files,label) as z:
                requirements=z.read("reference.txt")
                assert requirements==z.read("port.txt")
                installed = dict(s.split("==",1) for s in requirements.decode().splitlines() if "==" in s)
                assert {k:installed[k] for k in VERSIONS}==VERSIONS
                if incomplete:
                    assert not {"left.csv","right.csv"}.intersection(z.namelist())
                    total=None
                else:
                    slots=z.read("left.csv")
                    assert slots==z.read("right.csv")
                    table=list(csv.DictReader(io.StringIO(slots.decode())))
                    assert Counter(r["Table"] for r in table)=={"Array":259,"UFunc":43}
                    assert len({(r["Table"],r["Index"]) for r in table})==302
                    assert all(int(r["Reads"]) > 0 for r in table)
                    total = sum(int(r["Reads"]) for r in table)
                    names = {(r["Table"],r["Index"]):r["Function"] for r in table}
                    if all_slots is None: all_slots=names
                    assert names==all_slots
                plot=z.read("interop/figure.png")
                data=json.loads(z.read("interop/comparison.json"))
                expected={"/".join((side,*order)) for side in RECORD
                          for order in itertools.permutations(["scipy","pandas","matplotlib"])}
                assert set(data)==expected
                first=next(iter(data.values()))
                assert all(q==first and not q["changed"] for q in data.values())
                assert first["packages"]==VERSIONS and first["filter_checks"]==18
                assert first["canvas"]==[1000,400] and first["sha256"]["figure.png"]==digest(plot)
                folder="python-abi/"+label+"/"
                if not incomplete: dump(folder+"slots.csv",slots)
                dump(folder+"packages.txt",requirements)
                dump(folder+"comparison.json",data)
                dump(folder+"figure.png",plot)
                checks.append(dict(host=host, python=version, calls=total, plot=digest(plot), folder=folder))
                print("Checked installed CPython wheels",host,version,total,first["sha256"]["figure.png"])
    assert desc["conclusion"]==("failure" if failures else "success")
    print("Incomplete C probes",failures)
    desc["python_abi"] = checks


def verify_resize(item,desc,files):
    configs = [("ubuntu-24.04","3.14"), ("ubuntu-24.04","3.13"),("ubuntu-24.04","3.12"),
               ("ubuntu-24.04-arm","3.14"),("macos-latest","3.14")]
    before_count = 0
    assert len(desc["jobs"])==len(configs)==len(files)
    assert desc["conclusion"]=="failure"
    table = []
    for host, version in configs:
        name = f"inspect ({host}, {version})"
        incomplete=version=="3.14"
        expected = ["Run the unchanged original layout check",
                    "Record both original probes even if the first exits with an error"] if incomplete else []
        log = completed_log(desc,name,expected)
        assert log.count("C resize checks agreed on all 24 cases with both sets of headers")==2
        assert "fae7a6b0e4afec54f8f3510989876f0991f3cd0d" in log
        assert "All checks passed!" in log
        label=f"ownership-{host}-{version}"
        with fetch(desc,files,label) as z:
            folder=f"resize/{label}/"
            data=z.read("before.log").decode()
            before=re.findall(r"owners=(\d) check=(True|False) size=(\d)",data)
            counts=("1","2") if incomplete else ("2",)
            assert sorted(before)==sorted((c,"True",v) for c in counts for v in ("0","1","5"))
            before_count+=len(before)
            assert "cannot resize an array" in data
            assert b"C resize checks agreed on all 24 cases with both sets of headers" in z.read("after.log")
            assert z.read("port.json")==z.read("reference.json")
            py=json.loads(z.read("reference.json"))
            assert py["local"]==["returned",[0,10,0,0,0]] and py["temporary"]==["returned",None]
            assert py["aliased"][0]=="ValueError"
            assert py["call_method"][0]==("ValueError" if incomplete else "returned")
            for f in z.namelist():
                assert not f.startswith("/") and ".." not in f.split("/")
                if not f.endswith("/"):dump(folder+f,z.read(f))
            if incomplete:
                for f in ("wheel.log","port.log","layout.log"):
                    body=z.read(f)
                    assert b"grow.resize(5)" in body and b"cannot resize an array that may be referenced" in body
                assert "LOAD_FAST grow" in log and "LOAD_FAST_BORROW value" in log
                assert not {"before.csv","after.csv"}.intersection(z.namelist())
            else:
                assert b"C layouts, iterators, memory, ufunc and DType checks passed" in z.read("layout.log")
                assert z.read("before.csv")==z.read("after.csv")
                assert len(z.read("after.csv").splitlines())==303
        table.append(dict(host=host,python=version,before=len(before),after=0,checked=24,folder=folder,incomplete=incomplete))
        print("Native resize",host,version,len(before),"original discrepancies, 24 matched cases in two builds, two header sets, and two allocation modes. Layout incomplete:",incomplete)
    desc["resize"] = table
    assert before_count==24


def validate():
    assert __debug__
    TEMP.mkdir(exist_ok=True)
    RESULT.mkdir(exist_ok=True)
    records = []
    runs = {}
    old = history()
    for item in PLAN["runs"]:
        desc, files = info(item)
        n = item["id"]
        runs[n] = desc
        workflow = item["workflow"]
        if item.get("logged"):
            assert not files
            logged_controls(desc,item)
        elif workflow in ("whole-mac", "signal-component", "mac-tornado"):
            with fetch(desc, files, item["archive"]) as z:
                control_series(z, desc, item)
        if workflow in ("signal-cli","mpl-cli","native-events"):
            with fetch(desc,files,item["archive"]) as z:
                if item.get("missing_images"):
                    assert workflow=="mpl-cli" and desc["conclusion"]=="failure"
                    failed=[]
                    for profile in ("standard","extended"):
                        sessions=sorted(f for f in z.namelist() if f.startswith(profile+"/") and f.endswith(".log"))
                        assert len(sessions)==9
                        for f in sessions:
                            key=f[:-4]
                            log=z.read(f)
                            assert int(z.read(key+".exit"))==2 and b"The baseline image directory does not exist" in log
                            assert z.read(key+"-before.json")==z.read(key+"-after.json")
                            failed.append((key,digest(log)))
                    desc["fixture_failure"]=len(failed)
                    dump("controls/missing-images.tsv",tsv([["Session","Console SHA256"],*failed]))
                    print("Preserved fixture error on all three installations",len(failed))
                else:
                    direct_signal(z,desc,item)
        if workflow == "installed":
            for system in item.get("platforms", ["ubuntu-24.04", "ubuntu-24.04-arm", "macos-latest"]):
                for pkg in item.get("packages", ["scipy", "pandas", "matplotlib"]):
                    name = f"installed-{system}-{pkg}"
                    with fetch(desc, files, name) as z:
                        assert z.read("port.txt") == z.read("reference.txt")
                        dump(f"pairs/{n}/{system}/{pkg}/requirements.txt", z.read("port.txt"))
                        checked = dict(item, system=system, single=True, label={
                            "ubuntu-24.04": "Linux x86-64", "ubuntu-24.04-arm": "Linux Arm64",
                            "macos-latest": "Hosted Mac",
                        }[system])
                        if item.get("extended"):
                            checked["label"] += " + extras"
                        row = pair(z, "", checked, pkg)
                        if any(c["reference"] != c["port"] for c in row["changes"]):
                            assert desc["conclusion"] == "failure"
                        records.append(row)
        if workflow == "downstream":
            previous = len(records)
            records.extend(suites(item, desc, files))
            altered = any(c["reference"] != c["port"]
                          for row in records[previous:] for c in row["changes"])
            if altered:
                assert desc["conclusion"] == "failure"
        if workflow == "ci":
            ci_counts(n,desc)
        if workflow == "resize-owners":
            verify_resize(item,desc,files)
        if workflow == "consumer-abi":
            check_abi(n,desc,files)
        if workflow == "wheel-consumers":
            wheel_consumers(n,desc,files)
        if workflow == "release":
            built_packages(n,desc,files)
        if item.get("numpy"):
            numpy_suites(desc, files, workflow)
            if workflow == "other-systems":
                bad = [j for j in desc["jobs"] if j["conclusion"] != "success"]
                if "portable_failure" in item:
                    job, = bad
                    assert job["name"] == "macos-latest" and job["failed_steps"] == ["Rust tests"]
                    jid = item["portable_failure"]
                    assert job["url"].endswith("/job/"+str(jid))
                    raw = api(f"jobs/{jid}/logs", binary=True)
                    job["log_sha256"] = digest(raw)
                    log = raw.decode(errors="replace")
                    assert "ma_fuzz::case_58 ... FAILED" in log
                    assert "360 passed; 1 failed" in log and log.count(" ... FAILED") == 1
                    assert 'np.ma.inner(a, b)' in log and '6 of 9 are different' in log
                    assert 'Complex { re: inf, im: NaN } instead of ["nan","nan"]' in log
                    print("Preserved standalone Rust failure",jid,"ma_fuzz::case_58")
                else:
                    assert desc["conclusion"] == "success" and not bad
        if item.get("joint"):
            interop(n, desc, files)
            if item.get("clean"):
                assert desc["clean_installation_checked"]
        if item.get("slots"):
            with fetch(desc, files, "slot-reads") as z:
                raw = z.read("reference.csv")
                assert z.read("port.csv") == raw
                functions = list(csv.DictReader(io.StringIO(raw.decode())))
                assert Counter(r["Table"] for r in functions) == {"Array": 259, "UFunc": 43}
                assert len({(r["Table"], r["Index"]) for r in functions}) == 302
                assert all(int(r["Reads"]) > 0 for r in functions)
                desc["slot_reads"] = sum(int(r["Reads"]) for r in functions)
                print("All function slots", n, desc["slot_reads"], "reads per implementation")
                dump(f"slots/{n}.csv", raw)
        if workflow == "controls":
            with fetch(desc, files, "wheel-control") as z:
                original = json.loads(z.read("baseline.json"))
                assert original["repetitions"] == 8
                statuses = defaultdict(list)
                groups = []
                for trial in range(1, 9):
                    name = f"trial-{trial}/reference/matplotlib.tests.test_backends_interactive.json"
                    group = json.loads(z.read(name))
                    assert group["environment"] == original["environment"]
                    assert group["environment"]["packages"]["numpy"] == "2.5.3"
                    assert group["environment"]["packages"]["matplotlib"] == "3.11.2"
                    assert group["numpy_sha256"] == original["numpy_sha256"]
                    assert group["implementation"] == "reference" and group["attempts"] == 1
                    groups.append(group["tests"])
                for ident in set().union(*groups):
                    statuses[ident] = [g.get(ident, ["missing"])[0] for g in groups]
                for key, entries in original["changes_and_signal_test"].items():
                    assert statuses[key] == entries
                assert all(ident in original["changes_and_signal_test"] for ident, statuses_ in statuses.items()
                           if len(set(statuses_)) > 1)
                dump(f"control/{n}/summary.json", original)
                dump(f"control/{n}/trials.json", groups)
        if workflow == "replay":
            replay(desc, files)
            subprocess.run(
                [sys.executable, "-I", SOURCE / "tools/inspect_residuals.py"],
                env={k: v for k, v in os.environ.items() if k != "GH_TOKEN"}, check=True,
            )
    dump("workflows.json", runs)
    if "native" in PLAN:
        native_random(PLAN["native"]["random"])
        native_products(PLAN["native"]["products"])
    compare_installations(records)
    compare_history(records, old)
    if old is not None:
        old.close()
    return records, runs


def render(records, runs):
    body = []
    def add(s):
        body.append(s)
    def link(url, title):
        return f'<a href="{html.escape(str(url), quote=True)}">{html.escape(str(title))}</a>'
    def table(headers, rows):
        add("<div><table><thead><tr>" + "".join(f"<th>{x}</th>" for x in headers)
            + "</tr></thead><tbody>")
        for row in rows:
            add("<tr>" + "".join(f"<td>{x}</td>" for x in row) + "</tr>")
        add("</tbody></table></div>")

    add("""<!DOCTYPE html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>rustynumpy | Compatibility evidence</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:74rem;font:16px/1.55 system-ui,sans-serif;
padding:2.5rem 4%;color:#172f32;background:#fbfcfa}span{font-size:.8rem;font-weight:650;
letter-spacing:.13em;text-transform:uppercase;color:#115952}h1,h2,h3{line-height:1.2;letter-spacing:-.03em}
h1{font-size:clamp(28px,5vw,54px);margin:.55em 0 .4em}h2{margin:1.6em 0 .4em;font-size:1.65rem}
a{color:#006459;text-underline-offset:3px}p,li{max-width:82ch}p{margin:.8em 0 1.35em}
div{overflow:auto}table{border-collapse:collapse;min-width:100%;font-size:.85rem;
font-variant-numeric:tabular-nums;text-align:right}td,th{border-bottom:1px solid #dce4e4;padding:.63em .85em;
white-space:nowrap}td:nth-child(-n+2),th:nth-child(-n+2){text-align:left}
th{color:#1c4b49;background:#e7efec}tr:hover{background:#f0f5f3}strong{color:#a5320f}
summary{cursor:pointer;font-weight:650;color:#165756;margin-top:1em}img{width:min(100%, 800px)}
code{font-size:.9em}small{color:#446468}li{margin-bottom:.55em;overflow-wrap:anywhere}
article{border-left:.25rem solid #c26443;margin:1rem 0;padding:0 1.1em}
</style>
<span>rustynumpy &nbsp; / &nbsp; CPython 3.13</span>
<h1>NumPy 2.5.3 compatibility</h1>
<p>Each row compares two isolated implementations using the same unmodified PyPI wheels and tests.
The Rust build replaces <code>numpy</code>. Counts include ordinary passes and unexpected
successes (XPASS). A changed skip or expected failure also counts as a difference.</p>""")
    add("<p>Tested " + link(f"{BASE}/tree/{CODE}", "Rust implementation")
        + " · " + link("workflows.json", "Workflows and source hashes") + " · "
        + link("comparisons.tsv", "All comparisons") + " · "
        + link("changes.tsv", "Changes and ID shifts") + "</p>")
    direct = []
    for item in PLAN["runs"]:
        if item["workflow"] != "installed":
            continue
        selected = [r for r in records if r["id"] == item["id"]]
        counts = {key: sum((Counter(r["outcomes"][key]) for r in selected), Counter()) for key in RECORD}
        modified = [c for r in selected for c in r["changes"] if c["reference"] != c["port"]]
        lost = sum(c["lost_pass"] for c in modified)
        shared = sum(len(r["shared_failures"]) for r in selected)
        label = "With optional engines" if item.get("extended") else "Standard"
        print("Direct", item["id"], label, counts, len(modified), "changed", lost, "lost", shared, "shared failures")
        direct.append([label, link(runs[item["id"]]["html_url"], item["id"]),
                       *(f'{s["passed"] + s["xpassed"]:,}' for s in counts.values()),
                       len(modified), lost, shared])
    if direct:
        add("<h2>Clean installation totals</h2><p>Each test run on a different architecture counts "
            "separately. The two profiles have overlapping coverage. Shared failures are tests that "
            "also failed with the NumPy wheel. They count as zero passes for both sides.</p>")
        table(["Profile", "Run", "NumPy", "Port", "Changed", "Lost", "Shared failures"], direct)
    add("<h2>Three unmodified packages</h2><p>SciPy 1.18.1, pandas 3.1.2 and matplotlib 3.11.2. "
        "Each paired run uses a separate process per component or one pytest process for the "
        "entire package. The tables below cover hosted runners. "
        "The <a href='" + BASE + "/blob/" + CODE + "/docs/DOWNSTREAM.md'>project notes</a> "
        "and <a href='" + BASE + "/blob/59de477/docs/DOWNSTREAM.md'>M1 measurements</a> "
        "give the context for the Mac results.</p>")
    cols = ["Profile", "Package", "Run", "NumPy", "Port", "Changed", "Lost", "Shared failures", "ID shifts", "Data"]
    changes = [["Run", "Profile", "Package", "Trial", "Reference", "Port", "ID", "Port ID", "Parameters"]]
    comparisons = [["Run", "Commit", "Profile", "Package", "Trial", "Platform", "CPython", "Wheel passes",
                    "Port passes", "Changes", "Lost", "Shared failures", "ID shifts", "Table SHA256"]]
    sections = defaultdict(list)
    change_map = defaultdict(list)
    summaries = defaultdict(list)
    for item in records:
        n = item["id"]
        pkg = item["package"]
        tag = item["trial"]
        name = item["label"]
        code = runs[n]["head_sha"]
        outcomes = item["outcomes"]
        a, b = (sum(outcomes[s][k] for k in POSITIVE) for s in RECORD)
        delta = sum(c["reference"] != c["port"] for c in item["changes"])
        losses = sum(c["lost_pass"] for c in item["changes"])
        shared = len(item["shared_failures"])
        renamed = len(item["changes"]) - delta
        subfolder = "whole/" if item.get("additional") else ""
        host = item.get("system", "")
        if host:
            host += "/"
        path = f"pairs/{n}/{host}{pkg}/" + subfolder + (tag + "/" if tag else "") + "outcomes.json"
        if item.get("additional"):
            name += " (whole session)"
        results = link(path, "JSON") + " · " + link("tests/" + item["table_sha256"] + ".tsv", "TSV")
        for log in item.get("changed_logs", []):
            results += " · " + link(log["path"], log["side"]+" log")
        short = html.escape(name) + (" " + tag if tag else "")
        def warn(k):
            return f"<strong>{k}</strong>" if k else "0"
        env = item["environment"]
        row = [short, pkg, link(runs[n]["html_url"], n), f"{a:,}", f"{b:,}", warn(delta),
               warn(losses), shared, renamed, results]
        section = ("Direct installation under isolated Python" if item["workflow"] == "installed" else
                   "Component investigations" if item.get("group") else
                   "Whole packages in one session" if item.get("single") else "Packages by component")
        sections[section].append(row)
        comparisons.append([n, code, name, pkg, tag, env["platform"], env["python"].split()[0],
                            a, b, delta, losses, shared, renamed, item["table_sha256"]])
        summaries[n].append(f"{pkg} {a}/{b} ({delta} changed, {shared} shared)")
        for change in item["changes"]:
            changes.append([n, name, pkg, tag, change["reference"], change["port"], change["id"],
                            change.get("port_id", ""), " ".join(change.get("parameter_hex", []))])
            if change["reference"] != change["port"]:
                key = (change["id"], change["reference"], change["port"])
                change_map[key].append(link(path, str(n) + " " + tag))
    dump("comparisons.tsv", tsv(comparisons))
    dump("changes.tsv", tsv(changes))
    if change_map:
        add("<article><h3>Changed test outcomes</h3><ul>")
        for (ident, a, b), refs in change_map.items():
            add("<li><code>" + html.escape(ident) + f"</code> · {a} → {b}<br>"
                + " · ".join(refs) + "</li>")
        add("</ul></article>")
    add("<p>One session can collect more tests. In pandas, collecting the extension tests "
        "registers three more parameters for a DataFrame test. Each affected row counts only "
        "what pytest collected in that run. Do not add the rows together.</p>")
    add("<p>Open a JSON report to see hashes, package versions, targets, both outcome counts, "
        "every shared failure and each discrepancy. Each TSV links the two outcomes by original "
        "test ID. An ID shift records a single floating-point parameter one representable "
        "value apart in two passing cases. The raw labels and hexadecimal values are preserved. "
        "Every repetition below stands on its own.</p>")
    for section in ("Direct installation under isolated Python", "Whole packages in one session",
                    "Packages by component", "Component investigations"):
        if section not in sections:
            continue
        add("<h3>" + section + "</h3>")
        if section.startswith("Direct"):
            add("<p>Two fresh virtual environments. The replacement environment installed rustynumpy "
                "as numpy before pip resolved any consumers. Each interpreter used <code>-I</code> with "
                "no path overrides and pytest discovered the actual installed packages by module name. "
                "The version lists had to be identical.</p>")
        table(cols, sections[section])
    for n, lines in summaries.items():
        print(f"::notice title={n}::" + " | ".join(lines))

    controls = sorted((RESULT / "control").glob("*/summary.json"))
    if controls:
        add("<h2>NumPy wheel against itself</h2><p>The original interactive backend test file "
            "ran eight times in separate processes with only the original NumPy wheel. "
            "This is a reproducibility control. It does not replace any package result.</p>")
        for path in controls:
            data = json.loads(path.read_bytes())
            env = data["environment"]
            title = "Python " + env["python"].split()[0] + " · " + env["platform"]
            add("<p>" + link(path.relative_to(RESULT), title) + " · "
                + link(path.with_name("trials.json").relative_to(RESULT), "All eight trials") + "</p><ul>")
            for ident, statuses in data["changes_and_signal_test"].items():
                add("<li>" + html.escape(ident) + "<br>" + " · ".join(statuses) + "</li>")
            add("</ul>")
    manifests = sorted((RESULT / "interop").glob("*/comparison.json"))
    if manifests:
        add("<h2>The packages used together</h2><p>Each run compares pandas interpolation, "
            "SciPy transforms, 18 strided filters, the raw matplotlib canvas and PNG bytes "
            "in all six import orders per implementation. The image is from the first run.</p>")
        add(f'<img src="interop/{manifests[0].parent.name}/figure.png" alt="Interpolated values and frequency spectrum">')
        add("<p>" + " · ".join(link(p.relative_to(RESULT), p.parent.name) for p in manifests) + "</p>")

    checked_ci = [(n,r) for n,r in runs.items() if "ci_counts" in r]
    if checked_ci:
        add("<h2>Rust and Python checks</h2>")
        table(["Run","Rust passes","Rust ignored","Tools","Differential","Memory",
               "Object probes","Known differences","Counts"],[
            [link(r["html_url"],n), *[f'{v:,}' for v in r["ci_counts"].values()],
             link(f"checks/{n}.json","JSON")] for n,r in checked_ci])
        add("<p>The object checks found no new differences. The memory column counts "
            "the Python programs. The C, Cython and Fortran consumer logs were checked separately.</p>")
    for n,r in runs.items():
        if "package_count" in r:
            add("<h2>Package checks</h2><p>All 12 wheels, the source archive and 10 crates "
                "matched the SHA-256 values in the " + link(r["html_url"],"inspection job")
                + ". " + link(f"builds/{n}.tsv","Files and hashes") + "</p>")
    for n,r in runs.items():
        if "installed_consumer_results" in r:
            add("<h2>Using the installed rustynumpy wheels</h2><p>These are separate "
                "from the builds installed as numpy. Each environment installed a "
                "wheel from the package checks without upstream NumPy. The external "
                "modules used both capsules, a typed strided array, two static "
                "archives and five bit generators. " + link(r["html_url"],"Build logs") + "</p>")
            table(["Runner","CPython","C and Cython draws","Fortran","Result"],[
                [sysname,py,draws,fort,link("consumers/"+sysname+".json","JSON")]
                for sysname,py,draws,fort in r["installed_consumer_results"]])
    slot_tables = sorted((RESULT / "slots").glob("*.csv"))
    if slot_tables:
        add("<h2>Native function tables</h2>")
        for path in slot_tables:
            n = int(path.stem)
            add("<p>" + link(path.relative_to(RESULT), f"Run {n}") + " · "
                + str(runs[n]["slot_reads"]) + " table reads per build. The consumer reached all "
                "259 array and 43 ufunc function slots. Counting addresses supplements the separate "
                "checks for numerical results, layouts and reference ownership.</p>")
    checks = sorted((RESULT / "numpy").glob("*.json"))
    if checks:
        add("<h2>NumPy’s own tests</h2><p>Ordinary passes use the denominator in the NumPy report. "
            "The next column also includes XPASS for the wheel. An old pass can stop appearing "
            "after matching the wheel’s 16-byte long double. The JSON reports retain the IDs and "
            "reasons for every change from the previous port.</p>")
        rows = []
        for path in checks:
            data = json.loads(path.read_bytes())
            rows.append([link(path.relative_to(RESULT), path.stem),
                         *(f"{data[k][0]:,} / {data[k][1]:,}" for k in ("regular","including_xpass","f2py")),
                         data.get("gained", "—"), len(data["changed"]) if "changed" in data else "—",
                         data.get("lost_against_both", "—"), link("numpy/"+path.stem+".tsv","TSV")])
        table(["Run","Ordinary","With XPASS","f2py","Gained","Old passes changed","Lost vs both","Data"], rows)
    if (RESULT / "replay").is_dir():
        add("<h2>Recorded calls</h2><p>Strict byte comparisons with the pinned corpus. "
            "Both runs completed all 147 drivers. Differences remain on both sides. "
            "The verification job read the original records again and compared all 855,978 "
            "entries with each run’s saved outputs.</p>")
        rows = []
        for title in ("port", "wheel"):
            values = json.loads((RESULT / "replay" / (title + ".json")).read_bytes())["totals"]
            rows.append([link(f"replay/{title}.json", title),
                         *(f"{values.get(k, 0):,}" for k in ("match","different","kernel_match","kernel_difference")),
                         link(f"replay/{title}.jsonl", "JSONL")])
        table(["Run", "Same calls", "Changed calls", "Same kernels", "Changed kernels", "Differences"], rows)
        add("<p>" + link("replay/ordinary.tsv", "Hashes of all changed ordinary calls")
            + " · " + link("replay/descriptions.tsv", "Field differences by call")
            + " · " + link("replay/topics.json", "By topic")
            + " · " + link("replay/kernels.tsv", "Kernel differences by position")
            + " · " + link("replay/unshared-inspection.jsonl", "Selected records with different outcomes between builds")
            + " · " + link("replay/checks.json", "Totals")
            + " · " + link("replay/port-inspection.jsonl", "Complete inputs and outputs for inspection")
            + "</p><p>Finite floating-point component differences include the maximum absolute "
            "difference and the maximum difference scaled by the larger magnitude or one, whichever "
            "is greater. The 1e-5 marker helps locate cases for inspection. All byte differences "
            "still count, including changes to the sign of zero.</p>")
        add("<p>" + link("replay/residuals.tsv", "Matrix checks in extended precision")
            + " compare how closely each returned answer satisfies its defining equations. "
            "We measured reconstruction and orthogonality errors for SVD, eigenvector equation "
            "errors, scaled characteristic determinants for eigenvalues alone and scaled backward "
            "errors for linear systems. See "
            + link(f"{BASE}/blob/{os.environ['GITHUB_SHA']}/tools/inspect_residuals.py", "the formulas")
            + ". These diagnostics never change an outcome.</p>")
    if any(r["workflow"] == "installed" for r in records):
        add("<h2>Test discovery</h2><p>" + link("discovery/totals.tsv", "Counts by host and mode")
            + " · " + link("discovery/changes.tsv", "All raw test ID and outcome changes")
            + "</p><p>These tables compare each implementation with itself when tests are found "
            "in isolated site-packages and when workers run from the two package trees. "
            "They include every ID difference. Collection order, different hosts and the number "
            "of pytest sessions can affect these comparisons.</p>")
    if "history" in PLAN:
        earlier = PLAN["history"]
        add("<h2>Earlier measurements</h2><p>We verified every checksum in "
            + link(f"{BASE}/actions/runs/{earlier['run']}", "the earlier report")
            + " for " + link(f"{BASE}/tree/{earlier['source']}", earlier["source"][:7]) + ". "
            "The following comparisons track the same suites across revisions on separate hosts. "
            "They retain changes in automatically generated test names, including shifts in floating "
            "point parameters. Use the paired comparisons above for differences on a single host.</p>")
        add("<p>" + link("earlier/source.json", "Source and digest")
            + " · " + link("earlier/comparisons.tsv", "Comparison by suite")
            + " · " + link("earlier/changes.tsv", "Raw ID and outcome changes") + "</p>")
        for path in sorted((RESULT / "numpy").glob("*-cross-host.tsv")):
            add("<p>" + link(path.relative_to(RESULT), path.stem) + "</p>")
    if "native" in PLAN:
        products = json.loads((RESULT / "native/apple-products.json").read_bytes())
        random = json.loads((RESULT / "native/random.json").read_bytes())
        add("<h2>Numerical checks</h2>")
        add("<p>The two source comparisons below verify the exact files used before the changes "
            "were committed. Both checks use the same source blobs as the package build for all "
            "modified Rust files exercised by each experiment.</p>")
        add("<p>" + link(products["html_url"], "Apple Silicon") + " · "
            + link("native/apple-products.json","Product and solver data")
            + " · " + link("native/shared-residuals.tsv","Shared residual failures") + "</p>")
        add(f"<p>{products['grid']['count']:,} finite products and {products['exceptional']['count']:,} "
            "additional cases including infinities and warnings agreed. For SciPy ARPACK, "
            f"all {products['common_starts']:,} solutions with explicit starting vectors agreed. "
            f"A separate experiment with {products['solver_seeds']:,} seeds on the public eigs method "
            "matched the eigenvalue, eigenvector, residual and generator checks on both builds. "
            f"With {len(products['shared_solver_misses'])} seeds, both builds missed a tolerance. "
            "The separate experiments do not change the suite totals.</p>")
        if products.get("nonfinite_inner"):
            add(f"<p>The standalone Rust tests retained the portable BLAS result for masked inner products. "
                f"The Python extension matched the Apple Silicon NumPy wheel in {products['nonfinite_inner']:,} "
                "configurations involving infinity. " + link("native/apple-inner.txt","Input and output checks") + "</p>")
        add("<p>Unmodified SciPy test module logs " + " · ".join(
            link("native/arpack-"+key+".log", label) for key,label in
            [("left","NumPy 1"),("port","Rust"),("right","NumPy 2")]) + "</p>")
        add("<p>" + link(random["html_url"], "C random library")
            + " · " + link("native/random.json","Archive and source checks") + "</p>")
        table(["Host","Stream","Functions","Matched rows","Counts"], [
            [r["platform"],r["profile"],r["symbols"],f'{r["rows"]:,}',
             link("native/"+r["platform"]+"-"+r["profile"]+".tsv","TSV")]
            for r in random["samples"]])
    resize = [m for v in runs.values() for m in v.get("resize",[])]
    if resize:
        add("<h2>Ownership at PyArray_Resize</h2><p>The caller holds one, two or three strong references. "
            "Each comparison has 24 cases with both sets of headers and both allocation modes. "
            "A separate Python resize in the original long layout probe fails on both runtimes on 3.14. "
            "It adds a reference on the evaluation stack. Those jobs retain their failure.</p>")
        table(["Host","CPython","Original differences","After change","Other layout probe","Details"],
            [[r["host"],r["python"],r["before"],r["after"],
              "<strong>Incomplete</strong>" if r["incomplete"] else "Passed",link(r["folder"]+"before.log","Original")+
              " · "+link(r["folder"]+"after.log","After")+" · "+link(r["folder"]+"layout.log","Layout")+
              " · "+link(r["folder"]+"revision.diff","Source")] for r in resize])
    versions = [r for v in runs.values() for r in v.get("python_abi",[])]
    if versions:
        add("<h2>Installed consumers across Python versions</h2><p>Each row compares the original three PyPI wheels "
            "against NumPy and the Rust compatibility build on the same system. The additional interpreters "
            "ran all import orders. An incomplete C probe ended on the reference wheel at grow.resize(5) "
            "before it could record function reads. These are failed checks. The primary package suites use Python 3.13.</p>")
        table(["Machine","CPython","Function reads","Files","Plot"], [
            [r["host"],r["python"],str(r["calls"]) if r["calls"] is not None else "<strong>Incomplete</strong>",
             (link(r["folder"]+"slots.csv","Slots") if r["calls"] is not None else link(r["folder"]+"incomplete.txt","Failure"))+" · "+
             link(r["folder"]+"packages.txt","Versions")+" · "+link(r["folder"]+"comparison.json","Orders"),
             link(r["folder"]+"figure.png","PNG")] for r in versions])
    controls = [(k,ctrl) for k,v in runs.items() for ctrl in v.get("controls",[])]
    if controls:
        add("<h2>Same-host controls on Apple Silicon</h2><p>Each row covers nine fresh pytest "
            "sessions on one host. Two independent NumPy installations and the port each ran first, "
            "second and third. A changed pair has one or more test outcomes that differ. The two "
            "wheel installs are compared three times and each is compared with the port three times. "
            "These separate checks never replace a result in the package totals.</p>")
        if any(v.get('comparison_rebuilt_from_xml_and_console') for v in runs.values()):
            for d in runs.values():
                if d.get("recovered_scope"):
                    cause = ("The first report missed three collection skips and two skip labels joined to a truncated reason." if d["recovered_scope"]=="matplotlib via pytest CLI" else "Pytest printed the source path after the test ID.")
                    add("<p>" + html.escape(d["recovered_scope"]) + " had a reporting error. "+cause+" The workflow still reports failure. The comparison uses the original terminal output, JUnit XML and process exit status.</p>")
        if any(v.get("fixture_failure") for v in runs.values()):
            add("<p>The initial plain matplotlib command could not collect tests in any environment because the PyPI wheels omit baseline images. The " + link("controls/missing-images.tsv","18 failed collections") + " are separate. The corrected comparison uses the same pinned data archives as the normal installation tests.</p>")
        if any(c.get("log_only") for _,c in controls):
            add("<p>The standard macOS matplotlib job completed nine sessions but DNS resolution failed during artifact upload. Its log gives counts, the observed cases and all nine pair comparisons. Only these survived, so the full individual test lists for that diagnostic could not be verified a second time.</p>")
        table(["Profile","Options","IDs","Variable IDs","Two wheels","Wheel and port","Data"], [
            [link(runs[k]["html_url"], c["label"]), c["profile"], c["ids"], c["varied"],
             f'{c["between_wheels"]} / 3', f'{c["versus_port"]} / 6',
             (link(c["path"]+"/observed.tsv","Logged IDs") if c.get("log_only") else link(c["path"]+"/all.tsv","All IDs")) + " · " + link(c["path"]+"/totals.tsv","Counts")
             + " · " + link(c["path"]+"/details.json","Details")]
            for k,c in controls])
    events = [e for desc in runs.values() for e in desc.get("mac_events",[])]
    if events:
        add("<h2>Native macOS show</h2><p>The separate GUI diagnostic observes only the test's own show "
            "process from outside pytest. After eight seconds it requests a one-second sample of the waiting process. "
            "This extra observation can affect timing. The normal package runs do not run the sampler.</p>")
        def state(e, name):
            status, = [x for k,x in e["statuses"].items() if "sigint["+name+"-" in k]
            return status
        table(["Profile","Round and order","Show","Pause","Timeout in output","Sample"],[
            [e["profile"],e["tag"],state(e,"show"),state(e,"pause"),
             "Yes" if e["markers"]["TimeoutExpired"] else "No",
             link(e["path"],"Stack") if e["path"] else "—"] for e in events])
    add('<h2>Workflow outcomes</h2><p>This report checks the source data and recomputes '
        'the comparisons. A successful verification can include failed test jobs and '
        'strict byte mismatches. These results are preserved below.</p>')
    table(["Workflow","Run","Revision","Result"], [
        [r["name"], link(r["html_url"], n), r["head_sha"][:7],
         "success" if r["conclusion"] == "success" else "<strong>failure</strong>"]
        for n,r in runs.items()
    ])
    for n, source in runs.items():
        if source.get("superseded_jobs"):
            add("<p>Run " + str(n) + " completed on a second attempt. Newer runs in the same "
                "concurrency group cancelled the following jobs. These were the only outstanding "
                "jobs, and the remaining jobs passed on the first attempt. "
                + " · ".join(link(j["url"], j["name"]) for j in source["superseded_jobs"]) + "</p>")
    add("<details><summary>Unsuccessful jobs in the source workflows</summary><ul>")
    for run in runs.values():
        for job in run["jobs"]:
            if job["conclusion"] != "success":
                add("<li>" + link(job["url"], job["name"]) + " · "
                    + html.escape(", ".join(job["failed_steps"]) or job["conclusion"]) + "</li>")
    add("</ul></details>")
    add('<p><small>Use SHA256SUMS to verify the files after extraction.</small></p></html>')
    dump("index.html", "\n".join(body).encode())


def finish():
    page = (RESULT / "index.html").read_text()
    for target in re.findall(r'(?:href|src)="([^"]+)"', page):
        if not target.startswith("https://"):
            assert (RESULT / target).is_file(), target
    manifest = []
    for path in sorted(RESULT.rglob("*")):
        if path.is_file():
            manifest.append(f"{digest(path.read_bytes())}  {path.relative_to(RESULT)}\n")
    dump("SHA256SUMS", "".join(manifest).encode())
    subprocess.run(["sha256sum", "--quiet", "--check", "SHA256SUMS"], cwd=RESULT, check=True)
    print("Verified", len(manifest), "files")


if __name__ == "__main__":
    render(*validate())
    finish()
