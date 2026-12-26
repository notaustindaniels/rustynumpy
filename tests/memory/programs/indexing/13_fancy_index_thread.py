# As 10, without any special objects: another thread changes the indices while a[i, j] runs without the
# interpreter lock.
import threading
import time

import rustynumpy as np

a = np.ones((300, 300))
j = np.arange(20000) % 300
i, good, bad = j.copy(), j.copy(), np.full(20000, 10**6)
stop = False


def change():
    while not stop:
        np.copyto(i, bad)
        np.copyto(i, good)


thread = threading.Thread(target=change)
thread.start()
end = time.time() + 10
try:
    while time.time() < end:
        try:
            result = a[i, j]
        except IndexError:
            continue
        assert (result == 1).all(), "elements that are not in the array"
finally:
    stop = True
    thread.join()
print("ok")
