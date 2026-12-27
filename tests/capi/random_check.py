import numpy as np
import random_consumer as c

for name in ("PCG64", "PCG64DXSM", "MT19937", "Philox", "SFC64"):
    cls = getattr(np.random, name)
    x = np.random.SeedSequence(233, spawn_key=(17, 19), pool_size=8)
    x.spawn(3)
    f, g = cls(x), cls(x)
    assert f.ctypes is f.ctypes
    res = c.inspect(f, x)
    assert res == (g.random_raw(), g.random_raw(), np.random.Generator(g).random()), res
bg = c.Counter()
assert bg.random_raw() == 6
assert np.random.Generator(bg).random() == 7 / 1024
print(
    "Cython BitGenerator and SeedSequence passed", hasattr(np, "__rustynumpy_version__")
)
