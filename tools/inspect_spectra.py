"""Resolve the exceptional cases outside the decomposition residual checks."""

import io
import json
import sys
import zipfile
from collections import Counter

from mpmath import mp
import numpy as np

from inspect_residuals import array
from verify_results import api, digest, dump, tsv


def matrix(a):
    def scalar(x):
        if x.imag:
            return mp.mpc(float(x.real), float(x.imag))
        if abs(x.real) < 2**65 and x.real == int(x.real):
            return mp.mpf(int(x.real))
        return mp.mpf(float(x.real))
    return mp.matrix([[scalar(x) for x in row] for row in a])


def describe(exp, got):
    a = array(exp, exp["args"][0])
    if not np.all(np.isfinite(a)):
        return [str(a.tolist())[:250], "nonfinite input"]
    assert a.ndim == 2 and a.size < 1000
    results = [float(array(v, v["ok"])) for v in (exp, got)]
    op = exp["op"]
    affixes = exp["args"][1:], exp.get("kw")
    print("Data", a.shape, op, affixes, results, str(a.tolist())[:280])
    values = []
    for precise in (60, 120):
        with mp.workdps(precise):
            m = matrix(a)
            singular = list(mp.svd(m, compute_uv=False))
            high, low = singular[0], singular[-1]
            if op == "cond" and exp["args"][1] == 1:
                measure = mp.mnorm(m, 1) * mp.mnorm(m**-1, 1)
            elif op == "cond":
                measure = high / low if low else mp.inf
            elif op == "norm":
                measure = low
            else:
                raise ValueError(op)
            values.extend(mp.nstr(x, 16) for x in [high, low, measure])
    print("Precision", op, values)
    return [json.dumps(affixes), str(a.shape), *results, *values]


def main():
    uid, checksum = sys.argv[1:]
    assert uid.isdigit()
    raw = api("artifacts/" + uid + "/zip", binary=True)
    assert digest(raw) == checksum
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        fname = "replay/port-inspection.jsonl"
        source = z.read(fname)
        assert digest(source) + "  " + fname in z.read("SHA256SUMS").decode().splitlines()
    rows = [["Topic", "Index", "Function", "Argument details", "Shape", "Recording", "Port",
             "smax60", "smin60", "value60", "smax120", "smin120", "value120"]]
    tally = Counter()
    for entry in map(json.loads, source.splitlines()):
        e, g = entry["expected"], entry["observed"]
        op = e["op"]
        if not entry["topic"].startswith("linalg/"):
            continue
        if op == "gufunc" and e["args"][0] == "qr_r_raw":
            print("QR", e["args"], e.get("kw"), str(e["after"])[:320], str(g["after"])[:320])
        if op not in ("det", "slogdet", "cond", "norm", "inv", "solve"):
            continue
        if op in ("inv","solve") and "err" not in e and "err" not in g:
            continue
        key = [entry["topic"], entry["row"], op]
        result = describe(e, g)
        print("Check", *key, result[:4])
        tally[op] += 1
        rows.append([*key, *result])
    print("Additional cases", tally)
    dump("spectra.tsv", tsv(rows))


if __name__ == "__main__":
    main()
