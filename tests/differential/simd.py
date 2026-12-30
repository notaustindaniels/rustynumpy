"""Exercise every exported NumPy 2.5.3 SIMD function in two isolated processes.

Run from the checkout after building the port as numpy.

    python tests/differential/simd.py record build/wheel.json
    PYTHONPATH=build/port python tests/differential/simd.py record build/port.json
    python tests/differential/simd.py compare build/wheel.json build/port.json

For the side-by-side build, run the second command with the installed
rustynumpy wheel or through tools/dev.py and use --package rustynumpy.

Each record captures the vector tag and exact lane bits, the destination of
a store, or the returned scalar. Check exception flags before reading out
the result, since conversion to Python can itself set flags.
"""

import argparse
import json
import math
import platform
import random
import struct
import subprocess
import sys
from collections import Counter
from importlib import import_module
from pathlib import Path


def snapshot(t, v):
    if isinstance(v, t.vector_type):
        k = v.__name__[5:]
        if k[0] == "f":
            v = getattr(t, f"reinterpret_u{k[1:]}_{k}")(v)
        return k, list(v)
    if isinstance(v, (tuple, list)):
        return [snapshot(t, x) for x in v]
    if isinstance(v, float):
        # float.hex() loses the sign and payload of NaNs.
        return struct.pack(">d", v).hex()
    return v


def nan_cases(t, k, fn):
    """Track which operand survives a tie, including horizontal sums."""
    w = k[1:]
    n = getattr(t, "nlanes_" + k)
    load = getattr(t, "load_u" + w)
    cast = getattr(t, f"reinterpret_{k}_u{w}")
    one = 0x3F800000 if w == "32" else 0x3FF0000000000000
    nan = 0x7FC00000 if w == "32" else 0x7FF8000000000000
    numbers = cast(load([one] * n))
    nans = [cast(load([nan + i] * n)) for i in range(1, 4)]
    for op in ("muladd", "mulsub", "nmuladd", "nmulsub", "muladdsub"):
        for mask in range(1, 8):
            fn(op, *(v if mask & (1 << i) else numbers for i, v in enumerate(nans)))
    for op in ("add", "sub", "mul", "div", "max", "min", "maxn", "minn", "maxp", "minp"):
        fn(op, nans[0], nans[1])
    vector = cast(load([nan + i + 1 for i in range(n)]))
    # Build a signaling NaN from bits so Python cannot quiet it on input.
    snan = 0x7F800001 if w == "32" else 0x7FF0000000000001
    signaling = cast(load([snan] * n))
    # Optimizers can exchange the inputs of a commutative operation.
    # Include conditional addition and both quiet/signaling orders.
    mask = getattr(t, f"cvt_b{w}_u{w}")(load([-1] * n))
    other = cast(load([snan + 1] * n))
    for x in (signaling, nans[0]):
        for y in (other, nans[1]):
            for op in ("add", "mul"):
                fn(op, x, y)
            fn("ifadd", mask, x, y, numbers)
            for op in ("muladd", "mulsub", "nmuladd", "nmulsub", "muladdsub"):
                for z in (numbers, nans[2], signaling):
                    fn(op, x, y, z)
    # An early true or false lane cannot suppress the exception in a later one.
    for op, first in (("any", one), ("all", 0)):
        for last in (snan, nan):
            fn(op, cast(load([first] * (n - 1) + [last])))
    for op in ("max", "min", "maxn", "minn", "maxp", "minp"):
        fn("reduce_" + op, vector)
        fn("reduce_" + op, signaling)
        for other in (numbers, nans[0]):
            fn(op, signaling, other)
            fn(op, other, signaling)
    for op in ("notnan", "abs", "sqrt", "sum", "rint", "floor", "ceil", "trunc"):
        fn(op, signaling)
    for i in range(n):
        for j in range(i):
            lanes = [one] * n
            lanes[i], lanes[j] = nan + i + 1, nan + j + 1
            fn("sum", cast(load(lanes)))


def exercise(_simd, name, t, out, iteration):
    rng = random.Random(31 + iteration)
    seen = set()

    def run(fn, *args):
        seen.add(fn)
        func = getattr(t, fn)
        _simd.clear_floatstatus()
        value = func(*args)
        flags = _simd.get_floatstatus()
        encoded = snapshot(t, value)
        if fn.startswith("store"):
            encoded = snapshot(t, args[0])
        # Only the first parameter (and the sign for signed lanes) is
        # defined by NumPy on NEON, which divides 64-bit values directly.
        if platform.machine().lower() in ("arm64", "aarch64") and fn in (
            "divisor_u64",
            "divisor_s64",
        ):
            encoded = encoded[: 1 if fn == "divisor_u64" else 2]
        out.append([name, iteration, fn, flags, encoded])
        return value

    run("cleanup")
    types = ("u8", "u16", "u32", "u64", "s8", "s16", "s32", "s64", "f32", "f64")

    def typed(k):
        n = getattr(t, "nlanes_" + k)
        f = k[0] == "f"
        w = int(k[1:])
        b = "b" + k[1:]

        def random_value():
            if f:
                if iteration == 2:
                    return rng.choice([-0.0, 0.0, math.inf, -math.inf, math.nan, 1.0, -1.0])
                return math.ldexp(rng.uniform(-1, 1), rng.randint(-10, 10))
            return rng.getrandbits(w)

        values = [[random_value() for i in range(n)] for _ in range(3)]
        seq = [random_value() for i in range(n * 5)]
        a, c, d = (run("load_" + k, x) for x in values)

        def fn(op, *args):
            return run(op + "_" + k, *args)

        fn("zero")
        fn("setall", values[1][0])
        fn("set", *values[0])
        fn("setf", values[0][1], *values[2])
        fn("extract0", a)
        for op in ("loada", "loads", "loadl"):
            fn(op, seq)
        for op in ("store", "storea", "stores", "storel", "storeh"):
            fn(op, list(seq), a)
        pair = run("load_" + k + "x2", seq)
        run("store_" + k + "x2", list(seq), pair)
        for dst in types:
            run("reinterpret_" + dst + "_" + k, a)
        for op in (
            "add",
            "sub",
            "min",
            "max",
            "combine",
            "combinel",
            "combineh",
            "zip",
            "unzip",
            "cmpeq",
            "cmpneq",
            "cmpgt",
            "cmpge",
            "cmplt",
            "cmple",
            "and",
            "or",
            "xor",
        ):
            fn(op, a, c)
        if w != 64 or f:
            fn("mul", a, c)
        for op in ("any", "all", "not", "reduce_min", "reduce_max"):
            fn(op, a)
        if w != 64:
            fn("rev64", a)
        if w <= 16:
            fn("adds", a, c)
            fn("subs", a, c)
        if k == "u8":
            fn("andc", a, c)
        if k in ("u8", "u16"):
            fn("sumup", a)
            run(f"expand_u{w * 2}_" + k, a)
        if k in ("f32", "f64", "u32", "u64"):
            fn("sum", a)
        if not f:
            raw = (7, -7, 3, 1, 2, 2 ** (w - 1))[iteration]
            div = fn("divisor", raw)
            fn("divc", a, div)
            if w != 8:
                for op in ("shl", "shr", "shli", "shri"):
                    fn(op, a, rng.randrange(1, w))
        else:
            if iteration == 2:
                nan_cases(t, k, fn)
            fn("div", a, c)
            for op in ("muladd", "mulsub", "nmuladd", "nmulsub", "muladdsub"):
                fn(op, a, c, d)
            for op in ("minp", "minn", "maxp", "maxn"):
                fn(op, a, c)
                fn("reduce_" + op, a)
            for op in (
                "rint",
                "ceil",
                "floor",
                "trunc",
                "square",
                "sqrt",
                "abs",
                "notnan",
                "recip",
            ):
                fn(op, a)
            run("round_s32_" + k, *([a] if w == 32 else [a, c]))
        masks = [[rng.choice([0, -1]) for _ in range(n)] for _ in range(2)]

        def unpack(m):
            return run(f"cvt_{b}_u{w}", getattr(t, "load_u" + str(w))(m))

        m, r = map(unpack, masks)
        run("cvt_" + b + "_" + k, a)
        run("cvt_" + k + "_" + b, m)
        fn("select", m, a, c)
        fn("ifadd", m, a, c, d)
        fn("ifsub", m, a, c, d)
        if f:
            fn("ifdiv", m, a, c, d)
            fn("ifdivz", m, a, c)
        if iteration == 0:
            # A converted integer need not be all zeroes or all ones.
            # Test partially set bytes and lanes through each operation.
            mixed = unpack([1 if i % 2 else 1 << (w - 1) for i in range(n)])
            fn("select", mixed, a, c)
            fn("ifadd", mixed, a, c, d)
            fn("ifsub", mixed, a, c, d)
            if f:
                fn("ifdiv", mixed, a, c, d)
                fn("ifdivz", mixed, a, c)
        if k[0] == "u":
            for op in ("any", "all", "not", "tobits"):
                run(op + "_" + b, m)
            for op in ("and", "or", "xor"):
                run(op + "_" + b, m, r)
            if w == 8:
                for op in ("andc", "orc", "xnor"):
                    run(op + "_" + b, m, r)
            else:
                run("pack_b8_" + b, *([m, r] * (w // 16)))
        if w >= 32:
            lut_n = 32 if w == 32 else 16
            lut = [random_value() for i in range(lut_n)]
            idx = getattr(t, "load_u" + str(w))([rng.randrange(lut_n) for _ in range(n)])
            fn("lut" + str(lut_n), lut, idx)
            fn("permi128", a, *[rng.randrange(128 // w) for _ in range(128 // w)])
            if iteration == 0:
                # The 64-bit wrapper falls back as a pair, the 32-bit
                # wrapper falls back independently for each lane.
                fn("permi128", a, *([1, 2] if w == 64 else [0, 4, 2, 3]))
            for suffix, size in (("", 1), ("2", 2)):
                fills = values[0][:size]
                amount = max(1, n // size - 1)
                fn("load" + suffix + "_till", seq, amount, *fills)
                fn("load" + suffix + "_tillz", seq, amount)
                fn("store" + suffix + "_till", list(seq), amount, a)
                stride = [3, -3, 0, -2, 2, 4][iteration]
                fn("loadn" + suffix, seq, stride)
                fn("storen" + suffix, list(seq), stride, a)
                fn("loadn" + suffix + "_till", seq, stride, amount, *fills)
                fn("loadn" + suffix + "_tillz", seq, stride, amount)
                fn("storen" + suffix + "_till", list(seq), stride, amount, a)

    for kind in types:
        typed(kind)
    expected = {
        s
        for s in dir(t)
        if not s.startswith("_") and s != "vector_type" and callable(getattr(t, s))
    }
    assert expected == seen and len(seen) == 807, (expected - seen, seen - expected)

    if iteration == 0:
        for fn in sorted(seen):
            if fn == "cleanup" or fn.startswith("zero_"):
                continue  # Their empty call is already covered above.
            try:
                getattr(t, fn)()
            except (TypeError, ValueError) as error:
                out.append([name, iteration, fn, "arity", [type(error).__name__, str(error)]])
            else:
                raise AssertionError(f"{fn} accepted an empty argument list")


def compare(left, right):
    first, second = (json.loads(p.read_text()) for p in (left, right))
    assert not first["port"] and second["port"], "expected the NumPy wheel, then the Rust build"
    assert first["targets"] == second["targets"], (first["targets"], second["targets"])
    assert first["arm_dispatch"] == second["arm_dispatch"], (
        first["arm_dispatch"], second["arm_dispatch"]
    )
    assert first["imports"] == second["imports"], (first["imports"], second["imports"])
    expected, got = first["calls"], second["calls"]
    assert len(expected) == len(got)
    groups = Counter()
    examples = {}
    for x, y in zip(expected, got):
        assert x[:3] == y[:3]
        if x[3:] != y[3:]:
            key = (x[0], x[2], "value" if x[-1] != y[-1] else "flags")
            groups[key] += 1
            examples.setdefault(key, (x, y))
    print(
        "Compared",
        len(expected),
        "SIMD calls including flags,",
        sum(groups.values()),
        "differences",
    )
    for key, n in sorted(groups.items()):
        a, b = examples[key]
        print("MISMATCH", key, n, json.dumps(a)[:190], json.dumps(b)[:190])
    if groups:
        raise SystemExit(1)


def check_dispatch(np):
    """Check what this build actually compiled, including the active CPU mask."""
    cpu = np._core._multiarray_umath
    info = np.lib.introspect.opt_func_info
    table = info()
    assert table and table == cpu.__cpu_targets_info__
    baseline = "baseline(" + " ".join(cpu.__cpu_baseline__) + ")"
    for name, signatures in table.items():
        assert signatures, name
        for sig, targets in signatures.items():
            assert sig and set(targets) == {"available", "current"}
            available = targets["available"]
            assert available.endswith(baseline), (name, sig, targets)
            optional = available.removesuffix(baseline).split()
            assert all(k in cpu.__cpu_dispatch__ for k in optional)
            current = targets["current"]
            if current != baseline:
                assert current in optional and cpu.__cpu_features__[current], (name, sig, targets)
    # Check exact signature letters and the human-readable dtype filter.
    double = table["add"]["ddd"]
    assert info("^add$", "^d$") == {"add": {"ddd": double}}
    assert info("^add$", "^float64$")["add"]["ddd"] == double
    assert not info("^nonexistent_ufunc$")
    print("Dispatch", len(table), "functions,", sum(map(len, table.values())), "signatures")
    print("Double addition", double["current"], "from", double["available"])


def masked_imports(np):
    """Each private module reads the CPU masks when it is first imported."""
    cpu = np._core._multiarray_umath
    if not cpu.__cpu_dispatch__:
        return []
    # Change the environment in a fresh interpreter. Check the actual
    # modules enabled in _simd, the test dispatcher and the number of
    # warnings. Mutate the environment again before using either module.
    script = """
import json, os, sys, warnings
from importlib import import_module
root, pkg, before, after = sys.argv[1:]
sys.path.insert(0, root)
os.environ.pop("NPY_ENABLE_CPU_FEATURES", None)
os.environ["NPY_DISABLE_CPU_FEATURES"] = before
np = import_module(pkg)
cpu = np._core._multiarray_umath
original = cpu.__cpu_features__.copy()
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always", ImportWarning)
    os.environ["NPY_DISABLE_CPU_FEATURES"] = after
    vectors = import_module(pkg + "._core._simd")
    tests = import_module(pkg + "._core._umath_tests")
    os.environ["NPY_DISABLE_CPU_FEATURES"] = before
    enabled = [k for k, t in vectors.targets.items() if t is not None]
    assert cpu.__cpu_features__ == original
    count = sum(w.category is ImportWarning for w in caught)
    print(json.dumps([enabled, tests.test_dispatch(), count]))
"""
    root = Path(np.__file__).resolve().parent.parent
    start = [sys.executable, "-I", "-c", script, str(root), np.__name__]
    name = cpu.__cpu_dispatch__[0]
    return [
        json.loads(subprocess.check_output([*start, before, after]))
        for before, after in [("", name), (name, ""), ("", "UNKNOWN_FEATURE")]
    ]


def record(path, package):
    np = import_module(package)
    check_dispatch(np)
    _simd = import_module(f"{package}._core._simd")
    cases = []
    targets = {}
    for key, t in _simd.targets.items():
        assert getattr(_simd, key) is t
        if t is None:
            targets[key] = None
            continue
        attributes = {}
        for name in dir(t):
            if name.startswith("_") or name == "vector_type":
                continue
            value = getattr(t, name)
            if callable(value):
                assert value.__name__ == name and value.__self__ is t
                assert value.__module__ == t.__name__
            else:
                attributes[name] = value
        targets[key] = [t.vector_type.__name__, t.vector_type.__basicsize__, attributes]
        for iteration in range(6):
            exercise(_simd, key, t, cases, iteration)
    assert cases and np.__version__ == "2.5.3"
    # The Arm wheels have only one _simd target, but process CPU
    # feature masks for several additional hardware capabilities.
    arm_dispatch = None
    if platform.machine().lower() in ("arm64", "aarch64"):
        cpu = np._core._multiarray_umath
        arm_dispatch = [[name, cpu.__cpu_features__[name]] for name in cpu.__cpu_dispatch__]
    data = {
        "port": hasattr(np, "__rustynumpy_version__"),
        "targets": targets,
        "arm_dispatch": arm_dispatch,
        "imports": masked_imports(np),
        "calls": cases,
    }
    print("Recorded", len(cases), "calls with", np.__file__)
    path.write_text(json.dumps(data, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="action")
    capture = commands.add_parser("record")
    capture.add_argument("output", type=Path)
    capture.add_argument("--package", choices=("numpy", "rustynumpy"), default="numpy")
    check = commands.add_parser("compare")
    check.add_argument("wheel", type=Path)
    check.add_argument("port", type=Path)
    args = parser.parse_args()
    if args.action == "record":
        record(args.output, args.package)
    else:
        compare(args.wheel, args.port)


if __name__ == "__main__":
    main()
