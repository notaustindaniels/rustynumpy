# add_docstring() lets the docstring of any class point into the str. Python owns the docstring of a class that
# was defined in Python, and frees it together with the class, but this is not the start of an allocation.
import gc

import rustynumpy as np


def document():
    class Documented:
        pass

    try:
        np.lib.add_docstring(Documented, "Some text. " * 100)
    except (TypeError, RuntimeError):
        return  # refusing it would be fine
    assert Documented.__doc__.startswith("Some text.")


document()
gc.collect()
print("ok")
