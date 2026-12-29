"""Independent matrix product observations, with identical finite bytes."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys

OUT = Path("build/reports")


def check(name):
    import numpy as np
    assert hasattr(np,"__rustynumpy_version__") == (name=="port")
    rng = random.Random(36967)
    results = {}

    def sample(code, shape, order):
        arr = np.empty(shape,dtype=code,order=order)
        values = [complex(rng.uniform(-3,3),rng.uniform(-3,3)) for _ in range(arr.size)]
        arr[...] = np.array(values,dtype=code).reshape(shape)
        return arr

    def put(key, a, b):
        lhs = np.dot(a,b)
        rhs = a@b
        values = (a,b,lhs,rhs)
        results[key] = [hashlib.sha256(x.tobytes()).hexdigest()[:32] for x in values]
        if lhs.tobytes()!=rhs.tobytes() and not np.array_equal(lhs,rhs):
            raise AssertionError(key)

    for code in ("D","F"):
        for layout in ("C","F"):
            for m in range(2,33):
                for n in range(2,33):
                    a=sample(code,(m,n),layout)
                    for stride in (1,2):
                        v=sample(code,(n*stride,),"C")[::stride]
                        put(f"mv-{code}-{layout}-{stride}-{m}-{n}",a,v)
                        put(f"vm-{code}-{layout}-{stride}-{m}-{n}",v,a.T)
                        put(f"col-{code}-{layout}-{stride}-{m}-{n}",a,v[:,None])
                    if max(m,n)>16:
                        continue
                    for layout_b in ("C","F"):
                        for p in range(2,17):
                            b=sample(code,(n,p),layout_b)
                            put(f"mm-{code}-{layout}{layout_b}-{m}-{n}-{p}",a,b)

    print("Products checked",name,len(results))
    (OUT / ("grid-"+name+".json")).write_text(json.dumps(results))


def compare():
    left,port=[json.loads((OUT/("grid-"+name+".json")).read_text()) for name in ("left","port")]
    assert left.keys()==port.keys()
    groups=Counter()
    changed=[]
    for key, item in left.items():
        parts = key.split("-")
        assert item[:2]==port[key][:2]
        if item[2:]!=port[key][2:]:
            groups["-".join(parts[:3])] += 1
            changed.append(key)
    print("Compared",len(left),"product pairs. Differences",len(changed),groups,changed[:12])
    assert not changed


if __name__=="__main__":
    if sys.argv[1]=="compare":
        compare()
    else:
        check(sys.argv[1])
