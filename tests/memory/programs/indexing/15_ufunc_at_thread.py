# As 13 for np.add.at(a, i, values), which has loops of its own for a single index array.
import threading
import time

import rustynumpy as np

a = np.zeros(300)
i = np.arange(20000) % 300
good, bad = i.copy(), np.full(20000, 10**9)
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
            np.add.at(a, i, values)
        except IndexError:
            pass
finally:
    stop = True
    thread.join()
print("ok")
