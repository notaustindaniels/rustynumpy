# The inner loops of the quicksort have no bounds (`GUARDED` is off in rnp-sort), because
# the pivot and the first element stop them, as long as nobody changes the data. The GIL is
# released, however, and another thread can: "attempt to subtract with overflow" in this
# build, an access far outside of the array in a release build.
import sys
import threading
import time
import rustynumpy as np

sys.setswitchinterval(1e-5)
n = 20000
first, middle = 0, n // 2
before = np.full(n, "7")
before[[first, middle]] = "1", "5"  # "5" becomes the pivot, "1" stops the search
after = np.full(n, "9")
after[middle] = "0"  # nothing stops the search
a = before.copy()
stop = False


def change():
    while not stop:
        a[:] = before
        a[:] = after


thread = threading.Thread(target=change)
thread.start()
end = time.monotonic() + 15
try:
    while time.monotonic() < end:
        a.argsort()
finally:
    stop = True
    thread.join()
print("ok")
