# As 42 for `reduceat`: it releases the GIL after it has checked the
# indices, and another thread changes one of them. Reads from any address.
import sys
import threading
import time
import rustynumpy as np

sys.setswitchinterval(1e-5)
a = np.zeros(200000)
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
        np.add.reduceat(a, indices)
    except IndexError:
        pass  # refusing is right
stop = True
thread.join()
print("ok")
