# The radix sort behind argsort(kind="stable") and lexsort() of 16-bit integers counts the values first and reads
# them again to put the indices in their places. When another thread writes to the array in the meantime, there
# are more of some values than were counted, and the last ones end up behind the end of the result.
import threading
import time

import rustynumpy as np

a = np.zeros(5000, "i2")
contents = [np.random.default_rng(i).integers(-(2**15), 2**15, 5000, "i2") for i in range(3)] + [np.zeros(5000, "i2")]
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
        result = a.argsort(kind="stable")
        assert result.min() >= 0 and result.max() < 5000, "not an index"
finally:
    stop = True
    thread.join()
print("ok")
