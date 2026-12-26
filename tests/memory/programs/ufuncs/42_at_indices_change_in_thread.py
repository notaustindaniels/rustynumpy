# As 41 without any special class: `ufunc.at` releases the GIL after it has checked the
# indices, and another thread changes one of them. Writes to any address. (Fancy indexing,
# `a[indices]` and `take`, holds in the same test.)
import sys
import threading
import time
import rustynumpy as np

sys.setswitchinterval(1e-5)
a = np.zeros(1000)
indices = np.zeros(200000, "i8")
stop = False


def change():
    while not stop:
        indices[-1] = 10**12
        indices[-1] = 0


thread = threading.Thread(target=change)
thread.start()
end = time.monotonic() + 15
while time.monotonic() < end:
    try:
        np.add.at(a, indices, 1.0)
    except IndexError:
        pass  # refusing is right
stop = True
thread.join()
assert not a[1:].any()
print("ok")
