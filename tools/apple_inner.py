import numpy as np
from collections import Counter
import warnings
import math

a = np.ma.array(np.array(np.random.default_rng(647526).choice([0.5, -1.5, np.nan, np.inf, -np.inf, 2, 0, 3.25], (3, 4))).astype('c8'), mask=np.random.default_rng(647527).random((3, 4)) < 0.2)
b = np.ma.array(np.array(np.random.default_rng(755065).integers(-3, 6, (3, 4))).astype('c8'), mask=False)
def inspect(tag,a,b):
    print(tag)
    print("indices",a.strides,b.strides)
    for fn in (np.ma.inner,np.inner,lambda a,b:np.dot(a,b.T),lambda a,b:a@b.T,lambda a,b:np.einsum("ij,kj->ik",a,b)):
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter('always')
            out=fn(a,b)
        print(fn.__module__,fn.__name__,repr(out.tolist()), [str(w.message) for w in ws])
print(a,b)
print("masked",np.ma.inner(a,b))
for order in ("C","F"):
    for right in ("C","F"):
        inspect(order+right,np.array(a.filled(0),order=order),np.array(b.filled(0),order=right))
def fmt(x):
    return tuple('N' if math.isnan(v) else 'I' if math.isinf(v) else 'R' for v in (x.real,x.imag))
for code in "FD":
    for lhs in "CF":
        for rhs in "CF":
            for which in "ab":
                counts=Counter()
                examples={}
                for m in range(2,17):
                    for n in range(2,17):
                        for p in range(2,17):
                            x=np.full((m,n),2+0j,dtype=code,order=lhs)
                            y=np.full((n,p),2+0j,dtype=code,order=rhs)
                            (x if which=="a" else y)[0,0]=complex(math.inf,0)
                            with np.errstate(all="ignore"):
                                v=fmt(np.inner(x,y.T)[0,0])+fmt((x@y)[0,0])+fmt(np.dot(x,y)[0,0])
                            counts[''.join(v)]+=1
                            examples.setdefault(''.join(v),(m,n,p))
                print(code,lhs,rhs,which,dict(counts),examples)
