# a.repeat(counts) adds up the counts first and allocates the result without filling it. When another thread makes
# them smaller in the meantime, the rest of the result is what was in this memory before.
import threading
import time

import rustynumpy as np

a = np.ones(10**6)
counts = np.ones(10**6, int)
running, stop = False, False


def change():
    while not stop:
        if running:
            counts[...] = 0


thread = threading.Thread(target=change)
thread.start()
end = time.time() + 10
try:
    while time.time() < end:
        counts[...] = 1
        running = True
        try:
            result = a.repeat(counts)
        except (RuntimeError, ValueError):
            continue
        finally:
            running = False
        foreign = result[(result != 1) & (result != 0)]
        if foreign.size:
            print("not from the array:", foreign[:3])
            break
    else:
        print("ok")
finally:
    stop = True
    thread.join()
