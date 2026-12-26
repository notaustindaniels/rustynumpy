# As 13 for a[i, j] = values, which then writes to memory that does not belong to the array.
import threading
import time

import rustynumpy as np

a = np.zeros((300, 300))
j = np.arange(20000) % 300
i, good, bad = j.copy(), j.copy(), np.full(20000, 10**6)
values = np.ones(20000)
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
            a[i, j] = values
        except IndexError:
            pass
finally:
    stop = True
    thread.join()
print("ok")
