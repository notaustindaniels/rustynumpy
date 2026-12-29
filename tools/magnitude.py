"""Record magnitude bits for special complex components in public ufunc calls."""

import json
from pathlib import Path
import sys
import warnings

import numpy as np
from numpy._core._multiarray_umath import __cpu_features__ as cpu

side, config = sys.argv[1:3]
assert hasattr(np, "__rustynumpy_version__") == (side == "port")
assert np.__version__ == "2.5.3"
print(side, config, np.__file__, [k for k in ("X86_V3","X86_V4","ASIMD") if cpu.get(k)])
data = {}
for dt,bits,shift in (("F","u4",23),("D","u8",52)):
    ftype = np.dtype(dt.lower())
    inf = int(np.asarray(np.inf, dtype=ftype).view(bits))
    sign = 1 << (8 * ftype.itemsize - 1)
    q = 1 << (shift - 1)
    values = {"normal": int(np.asarray(3., dtype=ftype).view(bits)), "zero":0, "inf":inf,
              "snan":inf+5, "qnan":inf+q+7, "negative_s":sign+inf+9, "negative_q":sign+inf+q+11}
    z = np.empty(49,dtype=dt)
    for i, re in enumerate(values.values()):
        for j, im in enumerate(values.values()):
            z.real.view(bits)[7*i+j] = re
            z.imag.view(bits)[7*i+j] = im
    for src,out in ((1,1),(-1,-1),(-1,1),(1,-1),(2,1),(1,2)):
        a = np.empty(49 * abs(src),dtype=dt)[::src]
        a[:] = z
        b = np.empty(49 * abs(out),dtype=ftype)[::out]
        for use in ("initial","cached","masked"):
            args = {"where":np.ones(49,dtype=bool)} if use == "masked" else {}
            with warnings.catch_warnings(record=True) as caught,np.errstate(all="warn"):
                warnings.simplefilter("always")
                np.absolute(a, out=b, **args)
            rows = b.view(bits).tolist()
            key = f"{dt} {src} {out} {use}"
            data[key] = [rows, [str(x.message) for x in caught]]
            if (src,out) in ((1,1),(-1,1)) and use == "cached":
                print("Matrix", side, config, dt, src, data[key][1], list(values.keys()))
                for i, name in enumerate(values):
                    print(name, " ".join(
                        "NaN+"+str(x-inf-q) if inf+q <= x < sign else
                        "inf" if x == inf else "finite" if x < inf else hex(x)
                        for x in rows[i*7:i*7+7]))
Path(f"{side}-{config}.json").write_text(json.dumps(data))
