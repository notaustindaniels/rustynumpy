#!/usr/bin/env python3
"""Turn a run of NumPy's test suite into work orders.

    triage.py RESULT --round N [--min 25] [--write]

RESULT is a file written by `tools/acceptance/run.py --save` (RESULT.reasons lies next to it).
Every difference from the baseline belongs to one area (by test file or class). Differences with
the same cause form a cluster; a cause that shows up in several areas is owned by the area
that has most of it, and the others are told to leave it alone. With --write, one package text per
area goes to packages/A<N>-<area>.md and the arguments for the workflow to wf/args-a<N>.json.
"""
import argparse, collections, gzip, json, os, re, sys

S = "/tmp/claude-0/s/451962231063/scratchpad"
REPO = "/home/user/rustynumpy"

MA = r"_core/tests/test_multiarray\.py::"
AREAS = [  # the first match wins
    ("sort", "sorting, searching, selecting: sort, argsort, partition, lexsort, argmax, take, choose, putmask, nonzero",
     [MA + r"(test_(arg)?(sort|partition)|TestArgm|TestLexsort|TestTake|TestChoose|TestPutmask|TestCompress|TestRepeat|TestMinMax|TestClip|TestBytestringArrayNonzero|TestUnicodeArrayNonzero|TestBool\b|TestWhere)",
      r"_core/tests/test_(item_selection|hashtable)\.py"]),
    ("linear", "products of arrays, einsum, nditer: dot, matmul, vdot, inner, einsum, nditer, neighbourhood iterators",
     [MA + r"(TestMatmul|TestDot|TestInner|TestVdot|test_matmul|TestTextSignatures|TestNeighborhood|TestStackedNeighborhood|TestCAPI|TestFlat\b)", r"_core/tests/test_(nditer|einsum)\.py"]),
    ("index", "indexing, assignment, memory overlap, memmap", [MA + r"(TestFancyIndexing|TestScalarIndexing|TestSubscripting|TestAssignment|TestNewaxis|TestZeroRank)",
      r"_core/tests/test_(indexing|indexerrors|mem_overlap|memmap)\.py"]),
    ("array", "the ndarray object: creation, attributes, methods, flags, buffers, pickling, file input and output, coercion", [MA,
      r"_core/tests/test_(array_coercion|arrayobject|dlpack|api|protocols|conversion_utils|argparse|array_interface|multithreading|multiprocessing|extint128)\.py"]),
    ("dtype", "dtypes, casting, promotion, limits", [
      r"_core/tests/test_(dtype|numerictypes|casting_unittests|casting_floatingpoint_errors|custom_dtypes|arraymethod|getlimits|finfo|nep50_promotions|array_api_info|_exceptions)\.py"]),
    ("umath", "mathematical functions, half and long double", [r"_core/tests/test_(umath|umath_accuracy|umath_complex|half|longdouble|cpu_features|cpu_dispatcher)\.py"]),
    ("ufunc", "the ufunc machinery: calls, reductions, overrides, error state", [r"_core/tests/test_(ufunc|overrides|errstate)\.py"]),
    ("scalar", "scalar types: arithmetic, constructors, methods, printing, hashing", [r"_core/tests/test_(scalar\w*|abc)\.py"]),
    ("string", "text: string ufuncs, numpy.char, StringDType", [r"_core/tests/test_(strings|defchararray|stringdtype|unicode)\.py"]),
    ("datetime", "datetime64, timedelta64, busday functions", [r"_core/tests/test_datetime\.py"]),
    ("numeric", "numpy._core.numeric and printing: creation, comparison, correlate, statistics, records, array printing, regressions", [r"_core/tests/"]),
    ("libio", "numpy.lib files: npy, npz, loadtxt, savetxt, genfromtxt, records", [r"lib/tests/test_(io|loadtxt|format|_iotools|_datasource|recfunctions|packbits)\.py"]),
    ("lib", "the rest of numpy.lib", [r"lib/"]),
    ("linalg", "numpy.linalg, numpy.fft, matrices", [r"(linalg|fft|matrixlib)/"]),
    ("random", "numpy.random", [r"random/"]),
    ("ma", "masked arrays", [r"ma/"]),
    ("misc", "polynomials, numpy.testing, the package itself", [r""]),
]


def read(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf8") as f:
        return {n: o for o, n in (line.rstrip("\n").split("\t", 1) for line in f)}


def area_of(nodeid):
    for name, _, patterns in AREAS:
        if any(re.match(p, nodeid) for p in patterns):
            return name


def cause(reason):
    """(place, text) of a failure without the details that differ from test to test."""
    place, _, text = reason.partition(": ")
    if ":" not in place:
        place, text = "", reason
    text = re.sub(r"0x[0-9a-fA-F]+", "0x..", text)
    kind = text.split(":", 1)[0]
    if kind in ("AssertionError", "assert", "Failed") or text.startswith("assert "):
        # What was compared says little: the place in the test says more.
        return f"{kind} at {place}"
    text = re.sub(r"'[^']{25,}'|\"[^\"]{25,}\"", "'...'", text)
    text = re.sub(r"\d+(\.\d+)?", "N", text)
    return text[:160]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result"); ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--min", type=int, default=25, help="areas with fewer differences are joined")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    want = read(f"{REPO}/tools/acceptance/baseline.txt.gz"); got = read(a.result); why = read(a.result + ".reasons")
    diff = {n: (o, got.get(n, "missing")) for n, o in want.items() if got.get(n) != o}
    # Differences that are meant to be there: tools/acceptance/expected.txt.
    listed = [l.strip() for l in open(f"{REPO}/tools/acceptance/expected.txt", encoding="utf8") if l.strip() and not l.startswith("#")]
    meant = [n for n in diff if any(n == p or n.startswith((p + "::", p + "[", p + "/")) for p in listed)]
    print(f"{len(meant)} differ on purpose")
    for n in meant: del diff[n]
    print(f"{len(want) - len(diff)} of {len(want)} tests agree, {len(diff)} differ")
    areas = collections.defaultdict(dict)
    for n in diff:
        areas[area_of(n)][n] = cause(why[n]) if n in why else f"{diff[n][1]}, in NumPy {diff[n][0]}"
    # collection errors hide whole files: their reason is recorded under the file name
    hidden = {n: r for n, r in why.items() if n not in want}
    spread = collections.defaultdict(collections.Counter)
    for name, tests in areas.items():
        for c in tests.values():
            spread[c][name] += 1
    generic = re.compile(r"^(AssertionError|assert|Failed)\b|^worker .* crashed|^(missing|passed|skipped|xfailed|xpassed), in NumPy")
    owner = {c: k.most_common(1)[0][0] for c, k in spread.items() if len(k) > 1 and not generic.match(c)}
    titles = {n: t for n, t, _ in AREAS}
    groups, small = [], []
    for name, _, _ in AREAS:
        if areas.get(name):
            (small if len(areas[name]) < a.min else groups).append([name])
    if small:
        groups.append([n for g in small for n in g])
    packages = []
    for names in groups:
        pid = f"A{a.round}-{names[0] if len(names) == 1 else 'rest'}"
        tests = {n: c for name in names for n, c in areas[name].items()}
        clusters = collections.defaultdict(list)
        for n, c in tests.items():
            clusters[c].append(n)
        files = collections.Counter(n.split("::")[0] for n in tests)
        lines = [f"# {pid}: {'; '.join(titles[n] for n in names)}", "",
                 f"{len(tests)} tests of NumPy's own suite do something else on the port than on NumPy. Files:", ""]
        lines += [f"* `{f}`: {k} of {sum(m.split('::')[0] == f for m in want)}" for f, k in files.most_common()]
        for f, r in sorted(hidden.items()):
            if any(f.split("::")[0] == g for g in files):
                lines += [f"  The whole file cannot be loaded: {r}" if "::" not in f else f"  {f}: {r}"]
        mine, others = [], []
        for c, ns in sorted(clusters.items(), key=lambda x: -len(x[1])):
            (others if c in owner and owner[c] not in names else mine).append((c, ns))
        lines += ["", "## Causes to fix", ""]
        for c, ns in mine:
            extra = {k: v for k, v in spread[c].items() if k not in names} if c in owner else {}
            lines.append(f"* **{len(ns)}×** {c}" + (f"  (also {sum(extra.values())} tests of other areas: {', '.join(extra)})" if extra else ""))
            seen = set()
            for n in ns:
                key = n.split("[")[0]
                if key in seen: continue
                seen.add(key)
                if len(seen) > 4: break
                lines.append(f"    - `{n}`" + (f": {why[n]}" if n in why else f": {diff[n][1]}, in NumPy {diff[n][0]}"))
            rest = len({n.split('[')[0] for n in ns}) - 4
            if rest > 0: lines.append(f"    - ... and {rest} more test functions")
        if others:
            lines += ["", "## Causes that another area fixes in this round (leave them alone)", ""]
            lines += [f"* {len(ns)}× {c} -> A{a.round}-{owner[c]}" for c, ns in others]
        text = "\n".join(lines) + "\n"
        n_mine = sum(len(ns) for _, ns in mine)
        packages.append({"id": pid, "size": round(1 + min(len(mine), 60) / 20, 1), "needs": [], "files": sorted(files), "tests": len(tests)})
        print(f"{pid:14} {len(tests):6} tests, {len(mine):4} causes of its own ({n_mine} tests), {len(others)} left to others; {len(text)//1000} kB")
        if a.write:
            open(f"{S}/packages/{pid}.md", "w").write(text)
    if a.write:
        json.dump({"slots": 8, "round": a.round, "packages": packages}, open(f"{S}/wf/args-a{a.round}.json", "w"), indent=1)
    top = collections.Counter(c for t in areas.values() for c in t.values())
    print("largest causes:")
    for c, k in top.most_common(25):
        print(f"{k:6} {c}" + (f"   [{', '.join(spread[c])}]" if len(spread[c]) > 1 else ""))


main()
