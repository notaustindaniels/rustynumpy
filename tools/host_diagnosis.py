"""Review strictly reported effects of unlike hosts using original, unedited measurements."""
import json
from collections import Counter
from itertools import permutations
from pathlib import Path

from numpy_tests import BASELINE, Results, left_out
from compare_ports import matches_reference, passes, references
from verify_results import RESULT, SLUG, TEMP, api, dump, fetch, tsv


def verified(n, rev, workflow):
    run = api(f"runs/{n}")
    assert run["head_repository"]["full_name"] == SLUG and run["status"] == "completed"
    assert run["path"] == ".github/workflows/" + workflow + ".yml"
    assert run["head_sha"].startswith(rev) and run["run_attempt"] == 1
    desc = {k: run[k] for k in ("head_sha", "html_url", "conclusion")}
    desc["archives"] = {}
    archives = api(f"runs/{n}/artifacts?per_page=100")
    assert archives["total_count"] == len(archives["artifacts"])
    return desc, archives["artifacts"]


def environments(n, rev):
    desc, archives = verified(n, rev, "ci")
    stored = Results.load(BASELINE)
    print("Original baseline", stored.about, len(passes(stored)))
    def load(archive, path):
        with fetch(desc, archives, archive) as z:
            p = TEMP / Path(path).name
            p.write_bytes(z.read(path))
            return Results.load(p)
    live = load("numpy-reference", "reference.json.xz")
    previous = load("previous-outcomes", "numpy-tests.json")
    port = load("numpy-outcomes", "numpy-tests.json")
    assert not references(port, live, stored)
    for r in (live, previous, port):
        print(n, r.about, len(passes(r)), len(r.files))
    keys = ["Stored wheel", "Host wheel", "Previous port", "Port"]
    rows = [keys + ["Stored->port", "Reason", "From documented omissions", "Test"]]
    status = Counter()
    for f, test in sorted(passes(stored) | passes(live) | passes(previous)):
        expected, current, old, actual = [r.outcome(f, test) for r in (stored, live, previous, port)]
        if current.passes == actual.passes == expected.passes == old.passes:
            continue
        documented = left_out(f, test)
        method = "pass" if actual.passes else ("matches host skip" if actual.kind == "skipped"
                  and matches_reference(f, test, port, live) else "no match")
        kinds = [r.kind for r in (expected, current, old, actual)]
        status[tuple(kinds) + (method, bool(documented))] += 1
        rows.append([*kinds, method, actual.message, documented, f + "::" + test])
        if not actual.passes and not documented:
            print("Recorded pass", n, kinds, method, f, test, str(actual.message)[:210])
    print("Origin of changes", n, status)
    for a, baseline in (("stored", stored), ("live", live)):
        extra = [f+"::"+t for f, t, result in baseline.new_failures(port) if not left_out(f, t)]
        print("Other failures", n, a, len(extra), extra[:4])
    dump(f"baselines/{n}/archives.json", desc)
    dump(f"baselines/{n}/changes.tsv", tsv(rows))


def interrupt():
    desc, files = verified(52438902909, "bd9e29a470e74e043ce852551656b7b2145f45c6", "interrupt")
    assert desc["conclusion"] == "success"
    with fetch(desc, files, "macos-interactive-repeats") as z:
        summary = json.loads(z.read("summary.json"))
        assert z.read("left.txt") == z.read("right.txt") == z.read("port.txt")
        results = {}
        for t, order in enumerate(permutations(("left", "right", "port")), 1):
            for i, name in enumerate(order, 1):
                trial = f"{t}-{i}-{name}"
                r = json.loads(z.read(trial + ".json"))
                assert r["name"] == name and r["env"] == summary["env"]
                results[trial] = r
    assert len(results) == 18 and [r["name"] for r in results.values()] == summary["order"]
    first, *others = results.values()
    assert all(r["tests"].keys() == first["tests"].keys() and r["wheel"] == first["wheel"] for r in others)
    assert all(r["reference"] == first["reference"] for r in others if r["name"] != "port")
    assert all((r["implementation"] == first["implementation"]) == (r["name"] != "port") for r in others)
    assert summary["test_count"] == len(first["tests"])
    vary = 0
    rows = [["Test ID", *results]]
    for ident in sorted(first["tests"]):
        measures = [r["tests"][ident][0] for r in results.values()]
        assert set(measures) <= {"passed", "skipped", "failed", "xpassed", "xfailed"}
        rows.append([ident, *measures])
        if len(set(measures)) > 1:
            by_name = {k: [r["tests"][ident][0] for r in results.values() if r["name"] == k]
                       for k in ("left", "right", "port")}
            print("Varies", ident, by_name)
            assert summary["observations"][ident] == by_name
            vary += 1
    assert vary == summary["varying_outcomes"]
    dump("control/archives.json", desc)
    dump("control/summary.json", summary)
    dump("control/trials.tsv", tsv(rows))


def partial(n, rev):
    desc, files = verified(n, rev, "replay")
    for kind in ("replay", "reference-replay"):
        with fetch(desc, files, kind) as z:
            summary = json.loads(z.read("summary.json"))
            dump(f"partial/{n}/{kind}.json", summary)
            print("Partial", n, kind, summary["totals"])
            assert len(summary["runs"]) == 147
            missing = {k:v["missing"] for k,v in summary["topics"].items() if v.get("missing")}
            print("Omitted outputs", missing)
            assert sum(missing.values()) == summary["totals"]["missing"]
            for driver, record in summary["runs"].items():
                if not record["returncode"]:
                    continue
                log = z.read(f"logs/{driver}.log")
                dump(f"partial/{n}/{kind}/{driver}.log", log)
                print("Incomplete", kind, driver, record["returncode"], log.decode(errors="replace")[-530:])
    dump(f"partial/{n}/archives.json", desc)


if __name__ == "__main__":
    assert __debug__
    TEMP.mkdir(exist_ok=True)
    RESULT.mkdir(exist_ok=True)
    interrupt()
    for run, rev in ((52433479784, "b445752"), (52437217549, "0572c3d"), (52440181394, "83823cb")):
        environments(run, rev)
    print("Checked all three pairs against both baselines")
