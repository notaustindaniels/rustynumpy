# A loop runs in another thread without the GIL while the array is resized: it reads memory that is unmapped
# (or used by somebody else) by then.
import threading, time
import rustynumpy as np

a = np.ones(5_000_000)
results = []
thread = threading.Thread(target=lambda: results.append(np.sin(a).min()))
thread.start()
time.sleep(0.01)
try:
    a.resize(10, refcheck=False)
except (ValueError, BufferError):
    pass
thread.join()
assert results == [np.sin(1.0)] or len(a) == 10
print("ok")
