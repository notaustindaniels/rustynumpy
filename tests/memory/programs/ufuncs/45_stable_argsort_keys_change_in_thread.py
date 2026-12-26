# WRITES past the end of the work space. A stable `argsort` of numbers of 8 or 16 bits
# counts how often each value occurs, then reads the keys again to distribute them, with
# the GIL released. If another thread changes keys in between, the counts do not fit.
import sys
import threading
import time
import rustynumpy as np

sys.setswitchinterval(1e-5)
a = np.arange(20000, dtype="i2") % 1000
stop = False


def change():
    while not stop:
        a[5000:15000] = 999
        a[5000:15000] = 0


thread = threading.Thread(target=change)
thread.start()
end = time.monotonic() + 15
while time.monotonic() < end:
    a.argsort(kind="stable")
stop = True
thread.join()
print("ok")
