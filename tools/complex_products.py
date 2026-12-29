"""Observe the striding decisions behind complex ufunc rounding in both runtimes."""

from collections import Counter
import json
from pathlib import Path
import sys
import warnings

SHAPES = [(), (1,), (1, 1), (1, 1, 1), (2,), (3,), (7,), (1, 8), (3, 2), (64,)]
CASES = [
    ("double", 4.473058415356421e31 + 1.073534058371167e32j, None),
    ("double", 3.202719402550948e272 + 1.067694272089097e270j, None),
    ("mixed", complex(-3.511669703263937e20, 1.7976931348623157e308),
     complex(-1.1488807679991932e191, -8.988465674311579e307)),
    ("square", complex(1.7976931348623157e308, -2.5101973962374486e169), None),
]
NAMES = ("square", "double", "mixed", "different")
OUTPUTS = ("none", "fresh", "self", "view", "rhs", "rhsview")


def collect(side):
    import numpy as np
    from numpy._core._multiarray_umath import __cpu_features__ as features
    assert hasattr(np, "__rustynumpy_version__") == (side == "port")
    assert np.__version__ == "2.5.3"
    print(side, np.__file__, {k:v for k,v in features.items() if k in ("X86_V3","X86_V4","ASIMD")})
    results = {}

    def run(t, shape, mode, output, where, layout, left, right, key):
        def make(value):
            if layout == "normal":
                return np.full(shape, value, dtype=t)
            if layout == "step":
                return np.full((shape[0] * 2,), value, dtype=t)[::2]
            if layout == "negative":
                return np.full(shape, value, dtype=t)[::-1]
            return np.full((1,), value, dtype=t).reshape(())[None]
        a = make(left)
        b = a if mode == "double" else make(right if right is not None else left)
        args = [a] if mode == "square" else [a, b]
        kw = {}
        if output != "none":
            dest = {"self":a, "view":a.view(), "rhs":b, "rhsview":b.view(),
                    "fresh":make(0)}[output]
            kw["out"] = dest
        if where == "mask":
            kw["where"] = np.full(shape, True, dtype=bool)
        elif where == "gap":
            mask = np.full(shape, True, dtype=bool)
            mask.flat[::2] = False
            kw["where"] = mask
        with warnings.catch_warnings(record=True) as seen, np.errstate(all="warn"):
            warnings.simplefilter("always")
            z = (np.square if mode == "square" else np.multiply)(*args, **kw)
        flags = tuple(str(w.message) for w in seen)
        result = (np.asarray(z).tobytes().hex(), flags)
        results[key] = result
        return (z, flags)

    for i, (mode, a, b) in enumerate(CASES):
        t = "F" if i == 0 else "D"
        output = "rhs" if b is not None else "self"
        print("original", i, run(t, (1,1) if i == 3 else (1,), mode, output, "all",
                                 "normal", a, b, f"original {i}"))
    for shape in SHAPES:
        layouts = ["normal"]
        if len(shape) == 1:
            layouts.extend(["negative", "step"])
            if shape == (1,):
                layouts.append("zero")
        for layout in layouts:
            for mode in NAMES:
                for output in OUTPUTS:
                    if mode in ("double", "square") and output.startswith("rhs"):
                        continue
                    for where in ("all", "mask", "gap"):
                        if where == "gap" and (output == "none" or shape not in [(3,), (7,), (3,2)]):
                            continue
                        for t in ("F", "D"):
                            for kind, z in (("overflow", 1e32 if t == "F" else 1e230),
                                            ("finite", 1.1)):
                                x = complex(z,z)
                                y = complex(z,-z) if mode == "different" else None
                                key = " ".join((t, str(shape).replace(" ",""), mode, output, where, layout, kind))
                                run(t, shape, mode, output, where, layout, x, y, key)
    return results


def compare(name):
    a, b = (json.loads(Path(f"{name}-{s}.json").read_text()) for s in ("wheel","port"))
    assert a.keys() == b.keys()
    changes = [key for key in a if a[key] != b[key]]
    print("Changed", name, len(changes), "of", len(a))
    for col in range(7):
        print("By column", col, Counter(k.split()[col] for k in changes if not k.startswith("original")))
    print("Shape/output/mask", Counter(tuple(k.split()[i] for i in (1,3,4)) for k in changes
                                        if not k.startswith("original")).most_common(32))
    for key in changes[:10] + changes[-3:]:
        print(key, str(a[key])[:140], str(b[key])[:140])
    Path(f"{name}-changed.txt").write_text("\n".join(changes) + "\n")
    return bool(changes)


if __name__ == "__main__":
    task, name = sys.argv[1:]
    if task == "compare":
        raise SystemExit(compare(name))
    Path(f"{name}-{task}.json").write_text(json.dumps(collect(task)))
