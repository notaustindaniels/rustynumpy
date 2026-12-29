"""Study a single discrepancy after the unmodified ARPACK test module.

Observe SciPy's public call path. The separate common-input experiments
never change pytest options, RNG state, tolerances or test classification.
"""

import ast
from collections import Counter
import hashlib
import inspect
import json
from pathlib import Path
import sys

OUT = Path("build/reports")
SEED = 1749531706842957


def sha(x):
    return hashlib.sha256(x).hexdigest()


def check(name):
    import numpy as np
    import scipy
    from scipy.sparse.linalg._eigen.arpack.tests import test_arpack as cases
    from scipy.sparse.linalg._eigen.arpack import arpack as lib
    assert bool(getattr(np, "__rustynumpy_version__", None)) == (name == "port")
    assert np.__version__ == "2.5.3" and scipy.__version__ == "1.18.1"
    print("Environment", name, sys.version, np.__file__, scipy.__file__, flush=True)
    paths = [cases.__file__, lib.__file__]
    files = {Path(x).name:sha(Path(x).read_bytes()) for x in paths}
    data = cases.SymmetricParams().complex_test_cases[2]
    assert data.name == "gen-hermitian-Mc"
    a, m = (data[key].astype("F") for key in ("mat", "bmat"))
    tol, rtol, atol = cases._get_test_tolerance("F", np.asarray, data, "LM")
    print("Inputs", name, a.shape, a.strides, m.strides, sha(a.tobytes()), sha(m.tobytes()))
    print("Tolerances", tol, rtol, atol)
    keywords = [[kw.arg for kw in node.keywords]
                for node in ast.walk(ast.parse(inspect.getsource(lib.eigsh)))
                if isinstance(node, ast.Call) and isinstance(node.func,ast.Name) and node.func.id=="eigs"]
    print("Keywords in eigsh calling eigs", keywords)

    def run_upstream():
        try:
            cases.test_hermitian_modes(data, "F", "LM", np.asarray, None)
        except AssertionError as err:
            return str(err)
        return ""

    original = []
    for trial in range(2048):
        failure = run_upstream()
        if failure:
            original.append([trial,failure])
    print("Unchanged test function", name, 2048, "failures", len(original))
    if original:
        print("First", original[0][0], original[0][1][:430].replace("\n"," "))

    # Only observe calls in this separate diagnostic. Retain every result.
    trace = []
    def observe(frame, event, arg):
        if frame.f_code == lib.eigs.__code__ and event == "call":
            trace.append(["eigs", frame.f_locals["rng"] is None, frame.f_locals["v0"] is None])
        if frame.f_code == lib._ArpackParams.__init__.__code__ and event == "return":
            trace.append(["resid",frame.f_locals["self"].resid.tobytes().hex()])

    before = sys.getprofile()
    try:
        sys.setprofile(observe)
        observed = [run_upstream() for _ in range(16)]
    finally:
        sys.setprofile(before)
    print("Observed eigs arguments", name, Counter(tuple(row[1:]) for row in trace if row[0]=="eigs"),
          "distinct residuals", len({row[1] for row in trace if row[0]=="resid"}))
    supplied = np.random.default_rng(SEED)
    state = repr(supplied.bit_generator.state)
    lib.eigsh(a, k=2, M=m, which="LM", tol=tol, rng=supplied)
    print("Supplied generator unchanged", state == repr(supplied.bit_generator.state))
    reference = np.random.default_rng(257037128)
    solutions = []
    vectors = []
    for trial in range(2048):
        v = reference.uniform(-1.,1.,size=(6,2)).view(np.complex128).astype("F").ravel()
        vectors.append(v.tobytes().hex())
        # A public call with an explicit start vector. Both builds get the same bytes.
        w, x = lib.eigsh(a, k=2, M=m, which="LM", v0=v, tol=tol)
        order = cases.argsort_which(w,"F",2,"LM",None,None,"normal")
        w, x = w[order], x[:,order]
        lhs = np.dot(a,x)
        rhs = w * np.dot(m,x)
        ratio = float(np.max(np.abs(lhs-rhs)/(rtol*np.abs(rhs)+atol)))
        verified = bool(np.allclose(lhs,rhs,rtol=rtol,atol=atol))
        solutions.append([verified,ratio,w.tobytes().hex(),x.tobytes().hex()])
    print("Explicit starts", name, len(vectors), "failed residual", sum(not s[0] for s in solutions),
          "peak ratio", max(s[1] for s in solutions))
    # Save ordinary matrix-vector inputs and outputs for numerical analysis.
    products = []
    for n in [2,3,4,5,6,7,8,9,10,12,16,17,24,32]:
        for order in ("C","F"):
            for t in range(10):
                def sample(size):
                    return reference.uniform(-3.,3.,size=size+(2,)).view("D").reshape(size).astype("F")
                matrix = np.array(sample((9,n)),order=order)
                vector = sample((n,))
                y = matrix.dot(vector)
                column = matrix.dot(vector[:,None])
                products.append([n,order,t,matrix.tobytes().hex(),vector.tobytes().hex(),
                                 y.tobytes().hex(),column.tobytes().hex()])
    print("Distinct column versus vector returns", sum(p[5]!=p[6] for p in products))
    result = dict(name=name, sources=files, keywords=keywords, original=original,
        observed=observed,trace=trace,inputs=[a.tobytes().hex(), m.tobytes().hex()],vectors=vectors,
        solutions=solutions,products=products)
    (OUT/(name+".json")).write_text(json.dumps(result))


def compare():
    left, port, right = [json.loads((OUT/(n+".json")).read_text()) for n in ("left","port","right")]
    for other in (right,port):
        print("Comparing",other["name"])
        for key in ("sources","keywords","inputs","vectors"):
            print("Equal",key,left[key]==other[key])
        assert left["sources"]==other["sources"] and left["vectors"]==other["vectors"]
        if left["inputs"]!=other["inputs"]:
            for x,y in zip(left["inputs"],other["inputs"]):
                print("Matrix float words",[(i,x[i:i+8],y[i:i+8]) for i in range(0,len(x),8)
                                            if x[i:i+8]!=y[i:i+8]][:16])
        matched = list(zip(left["solutions"],other["solutions"],strict=True))
        print("Residual checks wheel then", other["name"], Counter((x[0],y[0]) for x,y in matched))
        print("Identical eigenvalues",sum(x[2]==y[2] for x,y in matched),
              "identical eigenvectors",sum(x[3]==y[3] for x,y in matched))
        counts = Counter()
        for x,y in zip(left["products"],other["products"],strict=True):
            assert x[:5]==y[:5]
            if x[5:]!=y[5:]:
                counts[tuple(x[:2])] += 1
        print("Different dot products",counts)


if __name__=="__main__":
    if sys.argv[1]=="compare":
        compare()
    else:
        check(sys.argv[1])
