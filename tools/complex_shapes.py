"""Map which shapes use separate complex partial sums on Apple Silicon."""
from collections import Counter
import ctypes as C
import json
from pathlib import Path
import os
import numpy as np

out = Path("build/cgemv")
out.mkdir(exist_ok=True,parents=True)
so = C.CDLL(str(out.resolve() / "order.dylib"))
rng = np.random.default_rng(142881)
limits = [*range(2,17),17,18,23,24,31,32,33,48,63,64,65]


def sample(code, shape):
    return rng.normal(size=shape+(2,)).view("D").reshape(shape).astype(code)


def assess(code,mat,v,p):
    m,n = mat.shape
    f = so.cf if code=="F" else so.cd
    f.argtypes = [C.c_void_p]*3 + [C.c_int]*3 + [C.c_void_p]
    f.restype = None
    prod = np.ascontiguousarray(np.dot(mat,v))
    u = np.ascontiguousarray(mat)
    x = np.ascontiguousarray(v)
    ret = np.zeros((m,p),dtype='I')
    f(u.ctypes.data,x.ctypes.data,prod.ctypes.data,m,n,p,ret.ctypes.data)
    return ret, bool(np.array_equal(prod,mat@v))


def gemv(code,order,stride):
    counts=Counter()
    by_len={}
    failed=[]
    for n in limits:
        all_rows = {}
        for m in limits:
            selections=[]
            for j in range(5):
                mat = np.array(sample(code,(m,n)),order=order)
                v = sample(code,(n*stride,))[::stride]
                rows, equal = assess(code,mat,v,1)
                selections.append(rows[:,0])
                if not equal:
                    counts["dot mm"]+=1
            common = np.bitwise_and.reduce(selections,axis=0)
            first = int(np.bitwise_and.reduce(common[:m//2*2]))
            tail = int(common[-1]) if m%2 else None
            all_rows[m]=common.tolist()
            counts[(n,first,tail)]+=1
            if not first or tail==0:
                failed.append((m,n,common.tolist()))
        by_len[n]=all_rows
    print("GEMV",code,order,stride,"inexact shapes",len(failed),"examples",failed[:2],"dot vs mm",counts["dot mm"])
    summary={}
    for n,rows in by_len.items():
        allpairs=np.bitwise_and.reduce([np.bitwise_and.reduce(row[:m//2*2]) for m,row in rows.items()])
        unpaired=np.bitwise_and.reduce([row[-1] for m,row in rows.items() if m%2])
        summary.setdefault((int(allpairs),int(unpaired)),[]).append(n)
    print("All adjacent pairs and odd last row",summary)
    (out/f"mv-{code}-{order}-{stride}.json").write_text(json.dumps(by_len))


def gemm(code,order_a,order_b):
    verdicts=Counter()
    bad=[]
    max_dims = list(range(2,17)) + [17,20,24,32]
    for n in max_dims:
        for m in max_dims:
            for p in [2,3,4,5,6,7,8,9,12,15,16,17,24,32]:
                mask = 3
                mm=True
                for rep in range(2):
                    a=np.array(sample(code,(m,n)),order=order_a)
                    b=np.array(sample(code,(n,p)),order=order_b)
                    mat,eq=assess(code,a,b,p)
                    mm = mm and eq
                    mask &= int(np.bitwise_and.reduce(mat.ravel()))
                verdicts[mask,mm]+=1
                if not mask&1 or not mm:
                    bad.append([m,n,p,mask,mm])
    print("GEMM",code,order_a,order_b,verdicts,"inexact <= 16",sum(max(x[:3])<=16 for x in bad),"examples",bad[:5])
    (out/f"mm-{code}-{order_a}{order_b}.json").write_text(json.dumps(bad))


def main():
    print(np.__version__, os.uname())
    for code in ("F","D"):
        for order in ("C","F"):
            for stride in (1,2):
                gemv(code,order,stride)
            for order_b in ("C","F"):
                gemm(code,order,order_b)


if __name__=="__main__":
    main()
