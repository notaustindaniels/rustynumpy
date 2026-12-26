# An object array that contains itself: `a + a` adds its element to itself, which is `a + a`
# again. Python objects raise RecursionError in such a case; here the stack overflows and
# the process ends with signal 11 (NumPy does the same).
import rustynumpy as np

a = np.empty(1, object)
a[0] = a
try:
    a + a
except RecursionError:
    pass
print("ok")
