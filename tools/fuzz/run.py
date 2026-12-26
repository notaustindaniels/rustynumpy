"""Compare the port with real NumPy on random calls.

    python tools/fuzz/run.py [--port DIR] [--seed N] [--count N] [--only TEXT] [--all-cpu-features]

Run it with the interpreter that has NumPy 2.5.3. DIR is the directory made by `tools/python/assemble.py`
(default build/python). Both sides execute the same lines, made by `cases.py` from the signatures of NumPy's
functions. Results, errors, warnings and changed arguments have to be the same, and numbers equal, except
for the rounding of the functions named in ROUNDED. Differences are grouped by function and kind, with the
shortest case of each group. Exit code 0: no difference.

Both sides use only what every x86-64 CPU has, because the vector code of NumPy rounds in its own way. With
--all-cpu-features they use everything, and differences in the last digits do not count.
"""

import argparse
import collections
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent
CASE_SECONDS = 20
MEMORY = 6 << 30  # bytes; larger requests are a MemoryError on both sides
ENVIRONMENT = {"OPENBLAS_NUM_THREADS": "1", "RUSTYNUMPY_NUM_THREADS": "1", "PYTHONHASHSEED": "0"}
BASELINE = {"NPY_DISABLE_CPU_FEATURES": "X86_V3 X86_V4 AVX512_ICL AVX512_SPR", "RUSTYNUMPY_CPU": "v2"}
# Results of linear algebra depend on the order of additions; NumPy promises no digits there.
ROUNDED = re.compile(r"^(@|scalar @|matmul|dot|inner|vdot|vecdot|matvec|vecmat|tensordot|einsum|convolve|correlate|cov|corrcoef|polyfit|roots|polyroots|polycompanion|det|slogdet|inv|pinv|eig\w*|cholesky|qr|svd\w*|solve|"
                     r"lstsq|cond|norm|\w+_norm|matrix_power|matrix_rank|tensorsolve|tensorinv|multi_dot|ma\.(dot|inner|innerproduct|convolve|correlate|cov|corrcoef|polyfit)|random\.multivariate_normal)$")


# In the two processes that execute the cases

def show(x, np, depth=0):
    """Everything that can be seen of a result, as data for JSON."""
    kind = f"{type(x).__module__}.{type(x).__qualname__}"
    if isinstance(x, np.ndarray):
        out = {"type": kind, "dtype": repr(x.dtype), "shape": repr(x.shape)}
        flags = x.flags
        out["flags"] = {"order": f"{int(flags.c_contiguous)}{int(flags.f_contiguous)}", "writeable": flags.writeable, "aligned": flags.aligned, "owndata": flags.owndata}
        if x.size > 1:
            out["strides"] = repr(tuple(s for s, n in zip(x.strides, x.shape) if n > 1))
        if isinstance(x, np.ma.MaskedArray):
            out["mask"] = repr(np.ma.getmaskarray(x).tolist())
            out["fill"] = repr(x.fill_value)
            x = x.filled() if x.dtype.names is None else x.data
        out["values"] = repr(np.asarray(x).tolist())
        return out
    if isinstance(x, np.generic):
        return {"type": kind, "dtype": repr(x.dtype), "values": repr(x)}
    if isinstance(x, (list, tuple)) and depth < 4 and len(x) < 200:
        return {"type": kind, "items": [show(item, np, depth + 1) for item in x]}
    if isinstance(x, dict) and depth < 4:
        return {"type": kind, "items": [[repr(k), show(v, np, depth + 1)] for k, v in x.items()]}
    if hasattr(x, "__next__") and depth == 0:
        return {"type": kind, "items": [show(item, np, 1) for _, item in zip(range(60), x)]}
    if isinstance(x, (int, float, complex, str, bytes, type(None), type, np.dtype, range, slice, memoryview)) or kind.startswith(("datetime.", "decimal.", "fractions.")):
        return {"type": kind, "values": repr(x)}
    return {"type": kind, "values": repr(x) if type(x).__repr__ is not object.__repr__ else ""}


def worker(source, start, target):
    """Executes the cases from number `start` on and writes one line for each."""
    import faulthandler
    import resource
    import warnings

    resource.setrlimit(resource.RLIMIT_AS, (MEMORY, MEMORY))
    import prelude

    np = prelude.np
    sys.stdout = sys.stderr = open(os.devnull, "w")  # noqa: SIM115
    common = {k: v for k, v in vars(prelude).items() if not k.startswith("__")}
    with open(source, encoding="utf8") as lines, open(target, "a", encoding="utf8") as out, open(f"{target}.trace", "w") as trace:
        for index, line in enumerate(lines):
            if index < start:
                continue
            case, space, answer = json.loads(line), dict(common), {}
            faulthandler.dump_traceback_later(CASE_SECONDS, exit=True, file=trace)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("ignore")
                try:
                    for name, text in case["vars"].items():
                        space[name] = eval(text, space)
                    before = {name: show(space[name], np) for name in case["vars"]}
                except Exception as error:
                    answer["setup"] = f"{type(error).__name__}: {error}"
                else:
                    warnings.simplefilter("always")
                    try:
                        try:
                            code = compile(case["code"], "case", "eval")
                        except SyntaxError:
                            exec(case["code"], space)
                        else:
                            answer["result"] = show(eval(code, space), np)
                    except Exception as error:
                        answer["error"] = [type(error).__name__, str(error)]
                    warnings.simplefilter("ignore")
                    after = {name: show(space[name], np) for name in case["vars"]}
                    answer["changed"] = {name: after[name] for name in after if after[name] != before[name]}
            answer["warnings"] = [f"{w.category.__name__}: {w.message}" for w in caught]
            faulthandler.cancel_dump_traceback_later()
            print(json.dumps(answer), file=out, flush=True)


# In the process that compares

def execute(source, count, path, tmp, name, baseline):
    """The answers of one side. A case that ends the process gets an answer that says so."""
    target = pathlib.Path(tmp) / f"{name}.jsonl"
    target.touch()
    env = dict(os.environ, **ENVIRONMENT, **(BASELINE if baseline else {}), PYTHONPATH=os.pathsep.join(filter(None, [str(path or ""), str(HERE)])))
    done = 0
    while done < count:
        process = subprocess.run([sys.executable, "-W", "ignore", str(HERE / "run.py"), "--worker", str(source), str(done), str(target)], env=env, cwd=tmp, check=False, capture_output=True, text=True)
        now = sum(1 for _ in open(target, encoding="utf8"))
        if now < count:
            if now == done and process.returncode == 1 and "Error" in process.stderr:
                sys.exit(f"{name} does not start:\n{process.stderr[-2000:]}")
            end = "takes too long" if process.returncode == 1 else f"crashed with exit code {process.returncode}"
            with open(target, "a", encoding="utf8") as out:
                print(json.dumps({"error": ["Crash", end], "warnings": []}), file=out)
            now += 1
        done = now
    return target


# (function, text of the case, error of the port or None if only elements differ, reason): differences that are meant to be.
KNOWN = [
    (r"\w+\.at", r"", "assignment destination is read-only", "NumPy writes into read-only memory"),
    (r"(irfft|hfft)\w*", r"\[\]|\b0\b", None, "NumPy reads the first element of an empty input"),
]
ADDRESS = re.compile(r"0x[0-9a-f]{6,}")


def numbers(text):
    """The numbers in the `repr` of nested lists, with their number of elements, or None if there is anything else."""
    names = {"nan": float("nan"), "inf": float("inf"), "np": type("np", (), {f"{kind}{bits}": staticmethod(lambda x: x) for kind in ("float", "complex") for bits in (16, 32, 64, 128)})}
    try:
        todo, out = [eval(text, {"__builtins__": {}}, names)], []
    except Exception:
        return None
    while todo:
        x = todo.pop()
        if isinstance(x, (list, tuple)):
            todo += x
        elif isinstance(x, (int, float, complex)) and not isinstance(x, bool):
            out += [complex(x).real, complex(x).imag]
        else:
            return None
    return out


def close(a, b, exact_nan=True):
    """Whether two texts differ only in the last digits of numbers, or in the signs of zeros."""
    x, y = numbers(a), numbers(b)
    if x is None or y is None or len(x) != len(y):
        return False
    if not exact_nan and any(abs(v) == float("inf") or v != v for v in x):
        return True  # what comes of infinities depends on the order of the operations
    scale = max([abs(v) for v in x if abs(v) < float("inf")] + [0.0])
    return all(v == w or v != v and w != w or abs(v - w) <= 1e-5 * max(abs(v), scale * 1e-2, 1e-300) for v, w in zip(x, y))


def differences(case, want, got, rounded):
    """The kinds of differences between two answers."""
    if want == got:
        return []
    if "setup" in want or "setup" in got:
        return ["setup"]
    texts = [ADDRESS.sub("0x..", json.dumps(side)) for side in (want, got)]
    if texts[0] == texts[1]:
        return []
    want, got = map(json.loads, texts)
    a, b = want.get("error"), got.get("error")
    if b and b[0] == "Crash" or a and a[0] == "Crash":
        return ["crash" if b and b[0] == "Crash" else "NumPy crashes"] if not (a and b and a[0] == b[0]) else []
    if b and ("not ported" in b[1] or b[0] == "PanicException"):
        return ["not ported" if "not ported" in b[1] else "panic"]
    known = [error for name, text, error, _ in KNOWN if re.fullmatch(name, case["name"]) and re.search(text, lines(case))]
    if b and not a and any(error and error in b[1] for error in known):
        return []
    out = []
    if bool(a) != bool(b):
        out.append("error instead of a result" if b else "result instead of an error")
    elif a:
        if a[0] != b[0]:
            out.append("other error")
        elif a[1] != b[1]:
            out.append("error text")
    elif want.get("result") != got.get("result"):
        out += of_results(want.get("result"), got.get("result"), rounded)
        # Elements that `where` leaves out of a new array have no value.
        if None in known or "where=" in case["code"] and ("out=" not in case["code"] or "out=None" in case["code"]):
            out = [kind for kind in out if kind not in ("values", "last digits")]
    x, y = want["warnings"], got["warnings"]
    if rounded:  # the kernels of a BLAS library compute more than they need, with any numbers
        x, y = ([text for text in side if not text.startswith("RuntimeWarning: ")] for side in (x, y))
    if x != y:
        out.append("warnings" if sorted(x) != sorted(y) else "order of warnings")
    if want.get("changed") != got.get("changed"):
        one, two = want.get("changed", {}), got.get("changed", {})
        kinds = [k for name in sorted({*one, *two}) for k in (of_results(one[name], two[name], rounded) if name in one and name in two else ["changed"])]
        out += [f"argument: {k}" for k in kinds]
    return sorted(set(out))


def of_results(want, got, rounded):
    if want == got:
        return []
    if want is None or got is None or want["type"] != got["type"]:
        return ["type"]
    if "items" in want or "items" in got:
        x, y = want.get("items", []), got.get("items", [])
        if len(x) != len(y):
            return ["length"]
        pairs = [(v[1], w[1]) if isinstance(v, list) else (v, w) for v, w in zip(x, y)]
        return [k for v, w in pairs for k in of_results(v, w, rounded)] or ["keys"]
    out = [key for key in ("dtype", "shape", "mask", "fill", "strides") if want.get(key) != got.get(key)]
    out += [f"flag {k}" for k in want.get("flags", {}) if got.get("flags", {}).get(k) != want["flags"][k]]
    if want.get("values") != got.get("values"):
        near = close(want["values"], got["values"], not rounded)
        if not (near and rounded):
            out.append("last digits" if near else "values")
    return out


def lines(case):
    return "; ".join([f"{name} = {text}" for name, text in case["vars"].items()] + [case["code"]])


def short(answer, width=230):
    if "error" in answer:
        text = ": ".join(answer["error"])
    else:
        text = json.dumps(answer.get("result", answer.get("setup")), ensure_ascii=False)
    extra = "".join(f" | {key} {json.dumps(answer[key], ensure_ascii=False)}" for key in ("changed", "warnings") if answer.get(key))
    text = " ".join(text.split())
    return (text if len(text) < width else text[:width] + "...") + (extra if len(extra) < width else extra[:width] + "...")


def main():
    if "--worker" in sys.argv:
        at = sys.argv.index("--worker")
        return worker(sys.argv[at + 1], int(sys.argv[at + 2]), sys.argv[at + 3])
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--port", type=pathlib.Path, default=HERE.parents[1] / "build" / "python")
    parser.add_argument("--self", action="store_true", help="compare NumPy with itself, to test this program")
    parser.add_argument("--seed", type=int, default=int(time.time()) % 1_000_000)
    parser.add_argument("--count", type=int, default=20_000)
    parser.add_argument("--only", help="part of the name of a function")
    parser.add_argument("--all-cpu-features", action="store_true")
    parser.add_argument("--show", type=int, default=40, help="number of groups to print")
    parser.add_argument("--save", type=pathlib.Path, help="write all differences as JSON lines")
    args = parser.parse_args()

    sys.path.insert(0, str(HERE))
    from cases import cases

    with tempfile.TemporaryDirectory() as tmp:
        source = pathlib.Path(tmp) / "cases.jsonl"
        made = list(cases(args.seed, args.count, args.only))
        source.write_text("".join(json.dumps(case) + "\n" for case in made), encoding="utf8")
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(2) as pool:
            sides = [("NumPy", None), ("port", None if args.self else args.port.resolve())]
            files = list(pool.map(lambda side: execute(source, len(made), side[1], tmp, side[0], not args.all_cpu_features), sides))
        answers = [[json.loads(line) for line in open(f, encoding="utf8")] for f in files]

    groups, failed = collections.defaultdict(list), 0
    save = open(args.save, "w", encoding="utf8") if args.save else None
    for case, want, got in zip(made, *answers):
        kinds = differences(case, want, got, args.all_cpu_features or bool(ROUNDED.match(case["name"])))
        failed += bool(kinds)
        for kind in kinds:
            groups[case["name"], kind].append((lines(case), want, got))
        if kinds and save:
            print(json.dumps({"name": case["name"], "kinds": kinds, "case": lines(case), "numpy": want, "port": got}), file=save)
    errors = sum("error" in want for want in answers[0])
    print(f"seed {args.seed}: {len(made)} cases ({errors} of them errors in NumPy), {failed} differ, {len(groups)} groups")
    kinds = collections.Counter()
    for (_, kind), found in groups.items():
        kinds[kind] += len(found)
    print("  " + ", ".join(f"{kind}: {n}" for kind, n in kinds.most_common()))
    ranked = sorted(groups.items(), key=lambda group: (-(group[0][1] in ("crash", "panic")), -len(group[1])))
    for (name, kind), found in ranked[: args.show]:
        text, want, got = min(found, key=lambda x: len(x[0]))
        print(f"\n{name}: {kind} ({len(found)} times)\n  {text}\n  NumPy: {short(want)}\n  port:  {short(got)}")
    if len(ranked) > args.show:
        print(f"\n... and {len(ranked) - args.show} more groups")
    return 1 if groups else 0


if __name__ == "__main__":
    sys.exit(main())
