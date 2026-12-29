"""Check for differences in pytest collection between two complete runs.

Each side of each pair is recorded separately. These comparisons investigate
the test environment. They never change or overwrite a same-host result.
"""
from collections import defaultdict
from pathlib import Path
from functools import cache
import json

from verify_results import api, fetch, recheck

ROOT = Path("build/collection")
ROOT.mkdir(parents=True, exist_ok=True)


@cache
def archive(n):
    run = api(f"runs/{n}")
    assert run["head_branch"] == "capi/compatibility" and run["path"].endswith("downstream.yml")
    return {"head_sha": run["head_sha"], "archives": {}}, api(f"runs/{n}/artifacts")["artifacts"]


def get(n, pkg):
    data = defaultdict(dict)
    parameters = defaultdict(dict)
    env = None
    traces = {}
    with fetch(*archive(n), "comparison-" + pkg) as z:
        for filename in z.namelist():
            if not filename.endswith(".json") or not filename.startswith(("reference/", "port/")):
                continue
            report = json.loads(z.read(filename))
            current = report["environment"]
            if env is None:
                env = current
            assert env == current and current["isolated"]
            side = report["implementation"]
            parameters[side].update(report["float_parameters"])
            for name, (outcome, reason) in report["tests"].items():
                assert name not in data[side]
                data[side][name] = outcome
                if outcome == "failed":
                    traces.setdefault(name, {})[side] = reason
    assert set(data) == {"reference", "port"}
    for ident, reason in traces.items():
        if ident == next(iter(traces)):
            print(n, pkg, "shared failures", len(traces), ident)
            for side, explanation in reason.items():
                print(side, str(explanation)[-270:])
    if traces:
        (ROOT / f"{n}-{pkg}.json").write_text(json.dumps(traces, indent=2))
    return env, data, parameters


def compare(first, second, pkg):
    a, left, old_params = get(first, pkg)
    b, right, new_params = get(second, pkg)
    print("Comparing", first, second, pkg)
    print("Hosts", a["platform"], b["platform"])
    print("Identical wheel hashes", a["wheel_code"] == b["wheel_code"])
    print("Different versions", sorted((k, a["packages"].get(k), b["packages"].get(k))
                                      for k in a["packages"].keys() | b["packages"].keys()
                                      if a["packages"].get(k) != b["packages"].get(k)))
    changes, original, labels = {}, {}, {}

    def parameters(tests, floating):
        return {"tests": {k: [v] for k, v in tests.items()}, "float_parameters": floating}

    for side, rows in left.items():
        matching = right[side]
        original[side] = [
            (key, rows.get(key), matching.get(key))
            for key in sorted(rows.keys() | matching.keys())
            if rows.get(key) != matching.get(key)
        ]
        # Separate runners can differ in AVX-512 support even if their
        # platform strings agree. Keep all raw changes and ULP evidence.
        pairs = recheck(parameters(rows, old_params[side]), parameters(matching, new_params[side]))
        names = set(pairs) | {key for key, _ in pairs.values()}
        labels[side] = pairs
        changes[side] = [entry for entry in original[side] if entry[0] not in names]
        print(side, len(changes[side]), changes[side][:10], "ID shifts", pairs)
    (ROOT / f"{first}-{second}-{pkg}.json").write_text(
        json.dumps(dict(original=original, one_ulp_pairs=labels, outcomes=changes), indent=2)
    )
    assert changes["reference"] == changes["port"]


for pkg in ("pandas", "matplotlib", "scipy"):
    compare(52227967633, 52419683075, pkg)
    compare(52227970971, 52419692608, pkg)
for pkg in ("pandas", "matplotlib"):
    get(52227981717, pkg)
get(52227950826, "scipy")
compare(52227950826, 52419668276, "pandas")
