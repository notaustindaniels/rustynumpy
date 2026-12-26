# Memory: `np.lib.add_docstring` lets `tp_doc` of a class point into the string
# (index/compiled.rs, `add_docstring`). For a class made by Python, `tp_doc` belongs to the
# class, which releases it when it goes: an address that never came from the allocator.
import gc
import rustynumpy as np


class Example:
    pass


try:
    np.lib.add_docstring(Example, "What this class is good for. " * 10)
except (RuntimeError, TypeError) as error:
    print(error)
del Example
gc.collect()
print("ok")
