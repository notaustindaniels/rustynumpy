# As 13 for ufunc.reduceat(a, i), which checks the indices before it releases the interpreter lock and reads them
# again afterwards.
import threading
import time

import rustynumpy as np

a = np.ones(20000)
i = np.arange(20000)
good, bad = i.copy(), np.full(20000, 10**8)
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
            np.add.reduceat(a, i)
        except IndexError:
            pass
finally:
    stop = True
    thread.join()
print("ok")
