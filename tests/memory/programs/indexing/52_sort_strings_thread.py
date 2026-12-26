# As 50 for sort() and partition() of strings, where the loops also subtract lengths and offsets that no longer
# fit together. In a release build the difference wraps, and what follows lies outside of the array.
import threading
import time

import rustynumpy as np

contents = [np.random.default_rng(i).integers(0, 10**6, 5000).astype("U5") for i in range(3)] + [np.zeros(5000, "U5")]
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
        a.sort()
        a.partition(2500)
except BaseException as error:
    print(type(error).__name__, error)
else:
    print("ok")
finally:
    stop = True
    thread.join()
