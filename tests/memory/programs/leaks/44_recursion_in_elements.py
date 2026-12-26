# Abort: a comparison of object arrays whose elements compare such arrays again, without end,
# overflows the C stack before Python's limit of 1000 calls is reached: each level takes more
# than 8 kB. The guard for this (support/recursion.rs) is not used by ufuncs. An optimised
# build crashes with `==`, too.
import rustynumpy as np


class Item:
    def __eq__(self, other):
        return (np.array([self], object) == 1)[0]


try:
    np.array([Item()], object) == 1
except RecursionError as error:
    print(error)
print("ok")
