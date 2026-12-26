# resize() frees memory that a view still uses, although refcheck is on: the check is `refcount > 2`, and
# `view.base` plus the call itself are only two references.
import rustynumpy as np

view = np.arange(1000)[2:500]
try:
    view.base.resize(10**6)
except ValueError:
    pass  # refusing it is right
assert view[:3].tolist() == [2, 3, 4], view[:3]
print("ok")
