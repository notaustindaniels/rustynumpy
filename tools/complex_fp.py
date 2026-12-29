"""Observe public NumPy behavior on Apple Silicon for GEMV and GEMM."""
from collections import Counter
from ast import literal_eval
import json
import math
from pathlib import Path
import warnings
import numpy as np

OUT=Path("build/observations")
OUT.mkdir(parents=True,exist_ok=True)
np.seterr(all="warn")
print(np.__file__, np.__version__)
rows={}
counts=Counter()
samples={}


def cls(x):
    return tuple('nan' if math.isnan(v) else 'inf' if v==math.inf else '-inf' if v==-math.inf
                 else 'zero' if v==0 else 'finite' for v in (x.real,x.imag))


def observe(key, op, a, b):
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        v=getattr(np,op)(a,b)
    msgs=tuple(str(s.message) for s in ws)
    kinds=cls(v.ravel()[0])
    k,order,p,m,n,kind=key
    rows[str((op,*key))]=[msgs,kinds]
    counts[k,p,op,kind,msgs,kinds]+=1
    samples.setdefault((k,p,op,kind,msgs,kinds),[order,m,n])
    with np.errstate(all="raise"):
        try:
            getattr(np,op)(a,b)
        except FloatingPointError:
            assert msgs,key
        else:
            assert not msgs,key


for code in ("D","F"):
    dtype="d" if code=="D" else "f"
    large=np.finfo(dtype).max.item()
    small=np.finfo(dtype).tiny.item()
    for order in ("C","F"):
        for p in (1,3):
            for m,n in ((2,2),(3,3),(5,6),(6,5),(8,8),(15,13),(16,16),(19,19),(32,32),(64,64)):
                values = {
                    "nan-A": (complex(math.nan,1),1+2j),
                    "nan-B": (1+2j,complex(1,math.nan)),
                    "inf-A": (complex(math.inf,1),1+2j),
                    "inf-B": (1+2j,complex(math.inf,1)),
                    "invalid-A": (complex(math.inf,1),1+0j),
                    "invalid-B": (1+0j,complex(math.inf,1)),
                    "inf-0": (complex(math.inf,0),0+0j),
                    "0-inf": (0+0j,complex(math.inf,0)),
                    "overflow": (complex(large,1),3+2j),
                    "underflow": (complex(small,1),complex(0.1,0.3)),
                    "zero": (0+0j,0+0j)
                }
                for key,(x,y) in values.items():
                    a=np.full((m,n),x,dtype=code,order=order)
                    b=np.full((n,) if p==1 else (n,p),y,dtype=code)
                    for op in ("dot","matmul"):
                        observe((code,order,p,m,n,key),op,a,b)

print("Total products",len(rows),"cases with warnings",sum(bool(v[0]) for v in rows.values()))
print("Warnings by mode",Counter((literal_eval(k)[0],literal_eval(k)[1],literal_eval(k)[3],tuple(w)) for k,(w,v) in rows.items() if w))
for key,n in sorted(counts.items()):
    if key[0]=="D" and key[2]=="matmul":
        print(key,n,samples[key])
(OUT/"results.json").write_text(json.dumps(rows))
