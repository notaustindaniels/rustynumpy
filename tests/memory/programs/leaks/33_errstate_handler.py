# State: what `np.errstate(call=...)` was given lives on after the block, until the extension
# is used again in a certain way (ufunc/extobj.rs, `destroy`). The destructor of the capsule
# drops a `Py<PyAny>` without telling PyO3 that the thread is attached to the interpreter.
import weakref
import rustynumpy as np


class Handler:
    def __call__(self, kind, flag):
        pass


handler = Handler()
alive = weakref.ref(handler)
with np.errstate(divide="call", call=handler):
    np.divide(1.0, np.zeros(1))
del handler
assert alive() is None, "the handler is still alive"
print("ok")
