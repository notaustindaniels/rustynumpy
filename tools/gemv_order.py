"""Measure the order used by the arm64 wheel for small complex products."""
import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np

OUT = Path('build/cgemv')
OUT.mkdir(exist_ok=True, parents=True)
rng = np.random.default_rng(47629241)


def samples(m, n, order, stride, columns=1):
    a = []
    b = []
    result = []
    matmul = []
    for _ in range(24):
        def fill(*shape):
            return rng.normal(size=shape+(2,)).view('D').reshape(shape).astype('F')
        mat = np.array(fill(m,n), order=order)
        x = fill(n*stride, columns)[::stride, :]
        if columns == 1:
            x = x[:,0]
        a.append(np.repeat(mat, columns, axis=0))
        b.append(np.tile(x.reshape(n, columns).T,(m,1)))
        result.append(mat.dot(x).ravel())
        matmul.append((mat @ x).ravel())
    return [np.concatenate(arr) for arr in (a,b,result,matmul)]


def reduce_lanes(accs, order):
    if order == 1:
        while len(accs)>1:
            half = len(accs)//2
            accs = [x+y for x,y in zip(accs[:half],accs[half:])]
    elif order == 2:
        while len(accs)>1:
            accs = [x+y for x,y in zip(accs[::2],accs[1::2])]
    else:
        z = accs[0]
        for v in accs[1:]:
            z = z+v
        return z
    return accs[0]


def candidates(a,b,im):
    n = a.shape[1]
    p = (a.imag if im else a.real).astype('d')
    q = (a.real if im else -a.imag).astype('d')
    x, y = b.real.astype('d'), b.imag.astype('d')
    prod1, prod2 = p*x, q*y
    zero = np.zeros(a.shape[0],'f')
    yield 'double', (prod1 + prod2).sum(axis=1).astype('f')
    for width in (1,2,4,8):
        if width>n:
            continue
        for toe in (0, 1, 2, 3, 4, 5):
            tail = (n % width or width) if toe else 0
            start = tail if toe==5 else 0
            stop = n if toe==5 else n-tail
            if stop==start and toe:
                continue
            if tail==1 and toe in (2,4):
                continue
            for op in ('chain','swapped','pair1','pair2','pair','independent','separate','plus','minus'):
                for fused in (True,False):
                    if not fused and op in ('pair','pair1','pair2','independent','swapped'):
                        continue
                    def step(acc,s,t,i,method):
                        r,s2 = prod1[:,i],prod2[:,i]
                        if method in ('swapped','minus'):
                            r, s2 = s2, r
                        if method in ('chain','swapped'):
                            if fused:
                                acc = ((acc+r).astype('f')+s2).astype('f')
                            else:
                                acc = acc+r.astype('f')+s2.astype('f')
                        elif method == 'pair1':
                            acc = acc+(r.astype('f')+s2).astype('f')
                        elif method == 'pair2':
                            acc = acc+(r+s2.astype('f')).astype('f')
                        elif method == 'pair':
                            acc = acc+(r.astype('f')+s2.astype('f'))
                        elif method == 'independent':
                            acc = acc+(r+s2).astype('f')
                        elif method in ('plus','minus'):
                            acc = (acc+r).astype('f')+s2.astype('f')
                        else:
                            if fused:
                                s,t = (s+r).astype('f'), (t+s2).astype('f')
                            else:
                                s,t = s+r.astype('f'), t+s2.astype('f')
                        return acc,s,t
                    lanes = [[zero,zero,zero] for _ in range(width)]
                    for j in range(start,stop):
                        k = (j-start)%width
                        lanes[k] = step(*lanes[k],j,op)
                    if toe in (3,4):
                        for j in range(stop,n):
                            k = j-stop if toe==3 else width-(n-j)
                            lanes[k] = step(*lanes[k],j,'pair')
                    for r in range(1 if width<4 else 3):
                        if op=='separate':
                            v = reduce_lanes([z[1] for z in lanes],r) + reduce_lanes([z[2] for z in lanes],r)
                            if toe==0:
                                yield f'{width}-{toe}-{op}-{int(fused)}-{r}-perlane', reduce_lanes([z[1]+z[2] for z in lanes], r)
                        else:
                            v = reduce_lanes([z[0] for z in lanes],r)
                        if toe in (1,2,5):
                            ts = [zero,zero,zero]
                            for j in (range(tail) if toe==5 else range(stop,n)):
                                if toe==1:
                                    v = step(v,zero,zero,j,'chain')[0]
                                else:
                                    ts = step(*ts,j,'pair')
                            if toe!=1:
                                v = v+ts[0]
                        yield f'{width}-{toe}-{op}-{int(fused)}-{r}',v


def check(name, values, verbose=False):
    a,b,expected,matmul = values
    n = a.shape[1]
    cols = []
    for imag in (False,True):
        goal = expected.imag if imag else expected.real
        best = []
        for key,v in candidates(a,b,imag):
            best.append((int((v==goal).sum()),key))
        best.sort(key=lambda p:-p[0])
        maximum=best[0][0]
        keys=[key for score,key in best if score==maximum]
        if verbose or maximum<len(goal):
            print(name, "imag" if imag else "real",maximum,"/",len(goal),keys[:10])
        cols.append([maximum,len(goal),keys])
    if not np.array_equal(expected,matmul):
        print("dot vs matmul",name,int((expected!=matmul).sum()))
    return cols


def main():
    print(sys.version,sys.platform, np.__version__, np.__file__)
    np.show_config()
    index = {}
    for m,n,columns in ((6,6,1),(6,6,2),(9,6,1),(6,5,1),(6,7,1),(6,4,1),(6,8,1),(6,12,1),(6,16,1),(6,17,1),(6,3,1),(6,2,1)):
        for order in ('C','F'):
            for stride in ((1,2) if n==6 and columns==1 else (1,)):
                key = f'{m}x{n}x{columns}-{order}-{stride}'
                rows = samples(m,n,order,stride,columns)
                np.savez(OUT/(key+'.npz'),a=rows[0],b=rows[1],y=rows[2],mm=rows[3])
                index[key] = check(key,rows,True)
    (OUT/'orders.json').write_text(json.dumps(index,indent=2))


if __name__ == "__main__":
    main()
