"""Exercise an unmodified SciPy eigs call with reproducible public arguments."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
import warnings

OUTPUT = Path("build/reports")


def fingerprint(*args):
    h = hashlib.sha256()
    for value in args:
        h.update(value.tobytes())
    return h.hexdigest()[:32]


def run_eigs(name, np):
    import scipy
    from scipy.sparse.linalg import eigs
    from scipy.sparse.linalg._eigen.arpack.tests import test_arpack as cases
    assert np.__version__=="2.5.3" and scipy.__version__=="1.18.1"
    data = cases.SymmetricParams().complex_test_cases[2]
    assert data.name == "gen-hermitian-Mc"
    a, m = [data[k].astype("F") for k in ("mat", "bmat")]
    tol, rtol, atol = cases._get_test_tolerance("F", np.asarray, data, "LM")
    exact = data['eval'].astype('F')
    exact = exact[cases.argsort_which(exact,"F",2,"LM",None,None,"normal")]
    rows = []
    misses = []
    # Separate numerical experiment only. eigsh drops the caller's rng
    # for complex matrices. Use eigs directly so both runs see the same
    # initial vectors and reverse-communication requests for randomness.
    for i in range(65536):
        rng = np.random.default_rng(i)
        z, x = eigs(a, 2, M=m, which="LM", tol=tol, rng=rng)
        w = z.real
        ind = cases.argsort_which(w,"F",2,"LM",None,None,"normal")
        w,x = w[ind],x[:,ind]
        lhs,rhs = np.dot(a,x), w*np.dot(m,x)
        vals_ok=bool(np.allclose(w,exact,rtol=rtol,atol=atol))
        vecs_ok=bool(np.allclose(lhs,rhs,rtol=rtol,atol=atol))
        ratio=float(np.max(np.abs(lhs-rhs)/(rtol*np.abs(rhs)+atol)))
        rest=rng.random(size=8)
        rows.append([fingerprint(w),fingerprint(x),fingerprint(lhs,rhs),fingerprint(rest),vals_ok,vecs_ok,ratio])
        if not vals_ok or not vecs_ok:
            misses.append((i,ratio))
    print("eigs",name,"inputs",fingerprint(a,m),"runs",len(rows),"unmet residual or value",
          len(misses),"examples",misses[:12],"max ratio",max(x[-1] for x in rows))
    (OUTPUT/f"eigs-{name}.json").write_text(json.dumps({"input":fingerprint(a,m),"outputs":rows}))


def run_products(name, np):
    def element(x):
        return tuple("NaN" if math.isnan(v) else float(v).hex() for v in (x.real,x.imag))
    rows = {}
    for code in ("D","F"):
        for order in ("C","F"):
            for n in (2,3,4,5,6,7,8,15,16):
                for p in (1,3):
                    m = 5
                    for where in ("A","B"):
                        for k in sorted({0,n//2,n-1}):
                            for j,v in enumerate((complex(math.inf,1),complex(1,math.inf),complex(-math.inf,0),
                                                  complex(0,-math.inf),complex(math.nan,1),complex(1,math.nan),
                                                  complex(-0.0,-0.0),complex(0,0),complex(1,-1))):
                                for t,u in enumerate((complex(2,3),complex(0,0),complex(1,0),complex(0,1))):
                                    a=np.full((m,n),u,dtype=code,order=order)
                                    b=np.full((n,p),u,dtype=code)
                                    if where=='A':
                                        a[2,k]=v
                                    else:
                                        b[k,0]=v
                                    if p==1:
                                        b=b[:,0]
                                    for op in ("dot","matmul"):
                                        with warnings.catch_warnings(record=True) as ws:
                                            warnings.simplefilter("always")
                                            r = np.dot(a,b) if op=="dot" else np.matmul(a,b)
                                        result=[element(x) for x in r.ravel()]
                                        rows[f"{op}-{code}-{order}-{n}-{p}-{where}-{k}-{j}-{t}"]=[result,[str(w.message) for w in ws]]
    print("Exceptional products",name,len(rows))
    (OUTPUT/f"exceptional-{name}.json").write_text(json.dumps(rows))


def compare():
    def data(key,name):
        return json.loads((OUTPUT/f"{key}-{name}.json").read_bytes())
    wheel=data("exceptional","left")
    port=data("exceptional","port")
    assert wheel.keys()==port.keys()
    changes=[k for k,x in wheel.items() if x!=port[k]]
    print("Different exceptional products and warning lists",len(changes),Counter(k[0:9] for k in changes))
    for k in changes[:8]:
        print("Change",k,[(r,s) for r,s in zip(wheel[k][0],port[k][0]) if r!=s][:1],wheel[k][1],port[k][1])
    a=data("eigs","left")
    b=data("eigs","port")
    print("Matrix input equality",a["input"]==b["input"])
    diffs=Counter(tuple(i for i,(r,s) in enumerate(zip(x,y,strict=True)) if r!=s)
        for x,y in zip(a["outputs"],b["outputs"],strict=True))
    print("eigs different fields by case",diffs)
    print("Residuals", Counter((x[5],y[5]) for x,y in zip(a["outputs"],b["outputs"],strict=True)))
    assert a["input"]==b["input"] and not changes
    assert all(x[:6]==y[:6] for x,y in zip(a["outputs"],b["outputs"],strict=True))


if __name__=="__main__":
    name = sys.argv[1]
    if name=="compare":
        compare()
    else:
        import numpy as np
        assert hasattr(np,"__rustynumpy_version__") == (name!="left")
        run_products(name,np)
        if name!="base":
            run_eigs(name,np)
