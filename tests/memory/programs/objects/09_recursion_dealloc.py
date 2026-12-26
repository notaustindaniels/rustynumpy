# Releasing a deeply nested chain of arrays overflows the stack: `dealloc` releases the elements and the
# base, which calls `dealloc` again, without a limit (array/mod.rs). Lists, tuples and dicts use CPython's
# "trashcan" for that. A linked list whose nodes are arrays is enough.
import sys
import rustynumpy as np

def elements(chain):
    node = np.empty(1, object)
    node[0] = chain
    return node

def fields(chain, dtype=np.dtype([("next", "O")])):
    return np.array((chain,), dtype)[()]

def bases(chain):
    return np.asarray(memoryview(chain))

cases = [elements, fields, bases]
for case in [c for c in cases if c.__name__ in sys.argv[1:]] or cases:
    chain = np.zeros(1)
    for _ in range(200000):
        chain = case(chain)
    del chain
print("ok")
