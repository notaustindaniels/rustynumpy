# Hang: `set_typeDict` stores a dict in a mutex and releases the old one while it holds the
# lock (descr/construct.rs, `set_type_dict`). A `__del__` that runs then and looks for a
# dtype by name waits for the same lock forever.
import faulthandler
import rustynumpy as np
from rustynumpy._core import multiarray


class Value:
    def __del__(self):
        global found
        found = np.dtype("float")


faulthandler.dump_traceback_later(20, exit=True)
types = np._core.numerictypes.sctypeDict
found = None
multiarray.set_typeDict({**types, "value": Value()})
multiarray.set_typeDict(types)
assert found == np.dtype(float)
print("ok")
