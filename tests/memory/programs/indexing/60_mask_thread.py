# a[mask] counts the elements first and allocates the result without filling it. When another thread clears
# elements of the mask in the meantime, the rest of the result is what was in this memory before.
import threading
import time

import rustynumpy as np

a = np.ones(10**6)
mask = np.ones(10**6, bool)
running, stop = False, False


def change():
    while not stop:
        if running:
            mask[...] = False


thread = threading.Thread(target=change)
thread.start()
end = time.time() + 10
try:
    while time.time() < end:
        mask[...] = True
        running = True
        try:
            result = a[mask]
        except RuntimeError:
            continue  # what a.compress(mask) does in this case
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
