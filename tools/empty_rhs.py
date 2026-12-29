"""Compare private and public least squares, including no response columns."""

from collections import Counter
from pathlib import Path
import json
import sys
import warnings


def check(side):
    import numpy as np
    from numpy.linalg import _umath_linalg as private

    assert hasattr(np, "__rustynumpy_version__") == (side == "port")
    assert np.__version__ == "2.5.3"
    print(side, np.__file__, flush=True)
    records = {}
    for t in "fdFD":
        for m,n in [(0,0),(0,2),(2,0),(1,1),(1,4),(4,1),(2,2),(3,2),(2,3),(16,7),(4,29),(30,30)]:
            for k in [0, 1, 2]:
                b = np.zeros((m,k), t)
                zero = np.zeros((m,n), t)
                a = np.eye(m, n, dtype=t)
                if t in "FD":
                    a *= 1j
                for layout,x in [("eye",a),("zero",zero),("stack",np.stack((a,zero,a)))]:
                    for name, func in [("private",private.lstsq),("public",np.linalg.lstsq)]:
                        key = f"{name} {t} {m}x{n} {k} {layout}"
                        with np.errstate(all="warn"), warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter("always")
                            try:
                                solution, residual, rank, values = func(x, b, 1e-4)
                            except np.linalg.LinAlgError as error:
                                records[key] = ["LinAlgError", str(error)]
                            else:
                                records[key] = [list(solution.shape), list(residual.shape),
                                                np.asarray(rank).tolist(), [str(v) for v in values.flat]]
                        records[key].append([str(w.message) for w in caught])
    for t, bits, raw in (("F","u4",0x7f800001),("D","u8",0x7ff0000000000001)):
        for step in [-3, -2, -1, 1, 2, 3]:
            for n in (1, 2, 31):
                z = np.ones(n*abs(step), dtype=t)
                z.real.view(bits)[:] = raw
                values = z[::step]
                for output in [-2, -1, 1, 2]:
                    y = np.zeros(n*abs(output), dtype=t.lower())[::output]
                    with np.errstate(all="warn"), warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        np.absolute(values, out=y)
                        np.absolute(values, out=y)
                    records[f"absolute {t} {n} {step} {output}"] = [
                        y.tobytes().hex(), [str(w.message) for w in caught]]
    Path(f"{side}.json").write_text(json.dumps(records), encoding="utf-8")
    print("Records", side, len(records), flush=True)


def compare():
    a,b = (json.loads(Path(f"{side}.json").read_text()) for side in ("wheel", "port"))
    assert a.keys() == b.keys()
    keys = [k for k in a if a[k] != b[k]]
    print("Changed", len(keys), "out of", len(a))
    print("Operations", Counter(k.split()[0] for k in keys))
    for op in ("public", "private", "absolute"):
        print("Breakdown", op, Counter((k.split()[1], *k.split()[3:]) for k in keys if k.startswith(op)))
        for k in [v for v in keys if v.startswith(op)][:7]:
            print("Example", k, str(a[k])[:200], str(b[k])[:200])
    Path("changed.json").write_text(json.dumps(keys))
    return bool(keys)


if __name__ == "__main__":
    if sys.argv[1] == "compare":
        raise SystemExit(compare())
    check(sys.argv[1])
