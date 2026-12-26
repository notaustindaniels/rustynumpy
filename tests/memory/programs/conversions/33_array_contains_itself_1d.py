# Stack overflow: SIGSEGV. An array with one axis that contains itself: a + 1 adds 1 to its element,
# which is the array, and so on. (NumPy crashes as well. Python's lists raise a RecursionError.)
import rustynumpy as np

a = np.empty(1, dtype=object)
a[0] = a
for action in (lambda: a + 1, lambda: a == a):
    try:
        action()
    except (RecursionError, ValueError):
        pass
a[0] = None
print("ok")
