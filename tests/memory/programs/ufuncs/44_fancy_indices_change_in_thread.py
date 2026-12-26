# WRITES to any address. Indexing with two or more index arrays checks a block of indices
# (`check_run`), then reads them once more to compute the addresses (`add_offsets`), with
# the GIL released. Another thread changes an index in between. (A single index array is
# read only once and holds.)
import sys
import threading
import time
import rustynumpy as np

sys.setswitchinterval(1e-5)
a = np.zeros((1000, 2))
rows = np.zeros(20000, "i8")
columns = np.zeros(20000, "i8")
stop = False


def change():
    while not stop:
        rows[-1] = 10**12
        rows[-1] = 0


thread = threading.Thread(target=change)
thread.start()
end = time.monotonic() + 15
while time.monotonic() < end:
    try:
        a[rows, columns] = 1.0
    except IndexError:
        pass  # refusing is right
stop = True
thread.join()
print("ok")
