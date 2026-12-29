"""Compare the common starting vectors and recompute generalized residuals.

The original test evaluates in complex64. Use complex128 for this independent
recalculation and retain the original pass/fail column for every trial.
"""
from collections import Counter
import io
import json
from pathlib import Path
import re
import numpy as np
from verify_results import api, fetch, dump, RESULT, TEMP, tsv, digest


def source(n, sha, name):
    obj = api(f"runs/{n}")
    assert obj["head_sha"]==sha and obj["run_attempt"]==1
    files = api(f"runs/{n}/artifacts")["artifacts"]
    desc = {"head_sha":sha, "archives":{}}
    result = fetch(desc, files, name)
    dump(f"run-{n}.json",desc)
    return result


def decode(row, code, shape):
    return np.frombuffer(bytes.fromhex(row),dtype=code).reshape(*shape)


def evaluate(report):
    a, b = [decode(raw,"<c8",(6,6)).astype("D") for raw in report["inputs"]]
    w = np.stack([decode(x[2],"<f4",(2,)) for x in report["solutions"]]).astype("d")
    v = np.stack([decode(x[3],"<c8",(6,2)) for x in report["solutions"]]).astype("D")
    starts = np.stack([decode(x,"<c8",(6,)) for x in report["vectors"]])
    assert all(np.isfinite(arr).all() for arr in (a,b,w,v,starts))
    assert v.shape==(2048,6,2)
    assert len(set(report["vectors"])) == len(starts)
    reference = np.random.default_rng(257037128).uniform(-1.,1.,(len(starts),6,2)).view(np.complex128).astype("F")
    print("Differing start components against independent stream",int((reference[:,:,0]!=starts).sum()))
    left = a@v
    right = w[:,None,:]*(b@v)
    errors = np.abs(left-right)
    scale = (np.linalg.norm(a,ord=2)+np.abs(w)*np.linalg.norm(b,ord=2))*np.linalg.norm(v,axis=1)
    residual = (np.linalg.norm(left-right,axis=1)/scale).max(axis=1)
    eps = 3000 * 2.**-23
    ratio = np.max(errors / (5*eps*np.abs(right)+eps), axis=(1,2))
    statuses = [x[0] for x in report["solutions"]]
    print("Condition numbers", np.linalg.cond(a), np.linalg.cond(b))
    print("Common start agreement against independent residual",
          Counter(zip(statuses, (ratio<=1).tolist(), strict=True)))
    print("Maximum relative backward error", residual.max(), "largest test ratio",ratio.max())
    print("Observed test failures",len(report["original"]),
          Counter("vector" if "Mismatched elements" in err and "/ 12" in err else "other" for _,err in report["original"]))
    print("Observed generator", Counter(str(item[1:]) for item in report["trace"] if item[0]=="eigs"),
          "unique start vectors", len(set(t[1] for t in report["trace"] if t[0]=="resid")))
    return np.column_stack([statuses,[x[1] for x in report["solutions"]],ratio,residual])


def orders(z):
    for item in sorted(z.namelist()):
        if not item.endswith('.npz') or '-C-' not in item or 'x2-' in item:
            continue
        data = np.load(io.BytesIO(z.read(item)), allow_pickle=False)
        a,b,y = (data[k] for k in ('a','b','y'))
        n = a.shape[1]
        # Each row of four products represents rr, -ii, ir, ri.
        prod = np.stack([a.real,-a.imag,a.imag,a.real],axis=-1).astype("d")
        prod *= np.stack([b.real,b.imag,b.real,b.imag],axis=-1)
        def finish(w):
            return np.column_stack((w[:,0]+w[:,1],w[:,2]+w[:,3]))
        expected = np.column_stack((y.real,y.imag))
        best = []
        def emit(key,result):
            best.append((np.count_nonzero(expected==result),key))
        for width in [1,2,4,8]:
            if width>n:
                continue
            tails = {n%width, n%width or width,0,1,2,3}
            for tail in sorted(tails):
                if tail>=n:
                    continue
                for start in (0,tail) if tail else (0,):
                    stop = n - tail + start
                    for fused in ("yes","no","first","second","late"):
                        state = np.zeros((width,len(a),4),dtype="f")
                        for i in range(start,stop):
                            ix=(i-start)%width
                            fused_here = (fused=="yes" or (fused=="first" and i<stop-width) or
                                          (fused=="second" and i>=stop-width) or (fused=="late" and i>=start+2*width))
                            state[ix] += prod[:,i] if fused_here else prod[:,i].astype('f')
                        for initial in (False,True):
                            for inside in (False,True):
                                for k in (0,1):
                                    work = state.copy()
                                    if inside:
                                        for i in range(tail):
                                            idx = (i-tail if k else i)%width
                                            term = prod[:,i if start else i+stop]
                                            work[idx] += term if initial else term.astype('f')
                                    for ordering in ('reduce','pair'):
                                        if ordering=='pair' and width<4:
                                            continue
                                        arr = work
                                        while True:
                                            merged = [finish(v) for v in arr]
                                            for reduce in [0,1] if len(merged)>=4 else [0]:
                                                key=f'l{width}-t{tail}-s{start}-{fused}-f{initial}-i{inside}-k{k}-{ordering}-{len(arr)}-{reduce}'
                                                while len(merged)>1:
                                                    half = len(merged)//2
                                                    pieces = (zip(merged[::2],merged[1::2]) if reduce else
                                                              zip(merged[:half],merged[half:]))
                                                    merged = [x+y for x,y in pieces]
                                                value=merged[0]
                                                if not inside and tail:
                                                    tail_sum = np.float32(0.)
                                                    for j in range(tail):
                                                        term=prod[:,j if start else j+stop]
                                                        if initial:
                                                            pair=finish(term.astype('f'))
                                                            if k:
                                                                tail_sum=tail_sum+pair
                                                            else:
                                                                value=value+pair
                                                        else:
                                                            for i in (0,1):
                                                                pair=term[:,i::2].astype('f')
                                                                if k:
                                                                    tail_sum=tail_sum+pair
                                                                else:
                                                                    value=value+pair
                                                    value=value+tail_sum
                                                emit(key,value)
                                                merged=[finish(v) for v in arr]
                                            if len(arr)==1:
                                                break
                                            if ordering=='pair':
                                                arr=arr[::2]+arr[1::2]
                                            else:
                                                half=len(arr)//2
                                                arr=arr[:half]+arr[half:]
        best.sort(key=lambda t:-t[0])
        print("Model",item, best[0][0], "/", expected.size,[key for v,key in best if v==best[0][0]][:3])


def main():
    TEMP.mkdir(exist_ok=True)
    RESULT.mkdir(exist_ok=True)
    with source(52460411849,"662c6c0cefbacbbd1bc465aeb2116cbe73c3f474","arpack-start-vectors") as z:
        names = ["left","right","port"]
        assert len({z.read(name+".txt") for name in names})==1
        raw = {name: json.loads(z.read(name+".json")) for name in names}
        assert all(obj["vectors"]==raw["left"]["vectors"] and obj["sources"]==raw["left"]["sources"]
                   for obj in raw.values())
        for name, report in raw.items():
            print(name, "installed tests", z.read(name+".log").decode(errors="replace").splitlines()[-1])
            assert all(0 <= index < 2048 and message for index,message in report["original"])
            assert len(set(i for i,_ in report["original"]))==len(report["original"])
            print("Inputs identical to first wheel", report["inputs"]==raw["left"]["inputs"])
            metrics=evaluate(report)
            dump(name+".tsv",tsv([["Trial","Vector hex","Original residual check passed","Original ratio",
                       "Recomputed ratio","Maximum backward error"]]+
                       [[i,vector,int(row[0]),*map(float,row[1:])] for i,(vector,row) in
                        enumerate(zip(report["vectors"],metrics,strict=True))]))
            dump(name+"-original.json",{key:report[key] for key in ["name","sources","keywords","observed","original","trace","inputs"]})

    with source(52442808786,"b3b5e9d03f60073c74e6e71515593fe7c5d540c8","comparison-scipy") as z:
        diff=json.loads(z.read("differences.json"))
        for record in diff:
            print("Original comparison", record["id"],record["reference"],record["port"])
            if "test_hermitian_modes" in record["id"]:
                print("Original test", record["port_reason"])
        dump("original-differences.json",diff)

    with source(52460670862,"1b7d18fca28a2cfe2ccc5b61ac0f931ffc811a07","complex-order") as z:
        orders(z)


if __name__=="__main__":
    main()
