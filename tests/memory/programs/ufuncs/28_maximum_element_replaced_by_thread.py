# As 22 without any trick: one thread calculates with an object array of fractions, another
# one replaces elements. `Fraction.__ge__` is Python code, so the threads take turns in the
# middle of an element; the element is released, and a pointer to it is stored in the result.
import sys
import threading
import time
from fractions import Fraction
import rustynumpy as np

sys.setswitchinterval(1e-5)
a = np.array([Fraction(1, 3)] * 50, object)
b = np.array([Fraction(1, 4)] * 50, object)
stop = False


def replace():
    while not stop:
        for i in range(50):
            a[i] = Fraction(i + 1, 3)


thread = threading.Thread(target=replace)
thread.start()
end = time.monotonic() + 15
while time.monotonic() < end:
    assert all(type(x) is Fraction for x in np.maximum(a, b))
stop = True
thread.join()
print("ok")
