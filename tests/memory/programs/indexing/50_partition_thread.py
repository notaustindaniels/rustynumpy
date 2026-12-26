# partition() of a contiguous array works in place, without the interpreter lock, and its inner loops have no
# bounds: they rely on a pivot that lies between other elements. When another thread writes to the array in the
# meantime they run out of it, and swap what they find there.
import threading
import time

import rustynumpy as np

contents = [np.random.default_rng(0).integers(0, 256, 5000, "u1"), np.zeros(5000, "u1")]
a = contents[0].copy()
stop = False


def change():
    while not stop:
        for x in contents:
            np.copyto(a, x)


thread = threading.Thread(target=change)
thread.start()
end = time.time() + 15
try:
    while time.time() < end:
        a.partition(2500)
finally:
    stop = True
    thread.join()
print("ok")
