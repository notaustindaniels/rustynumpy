# Memory: `resize` releases memory that a view still uses. Its reference check allows two
# references, meant for a variable and for the call itself (array/shape.rs,
# `check_references`). Here it is the view and the call. According to the documentation, the
# check is there "to make sure you do not use this array as a buffer for another Python object".
import rustynumpy as np

view = np.arange(1000.0)[:]
try:
    view.base.resize(0)
except ValueError:
    print("refused")
assert view.sum() == 499500, view.sum()
print("ok")
