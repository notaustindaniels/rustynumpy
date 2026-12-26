# Aborts the process: "memory allocation of 8796093022208 bytes failed". Pickling an array of objects
# collects them in a Vec first, and Rust's Vec aborts if there is not enough memory. np.broadcast_to
# creates an array of any size without needing memory. NumPy raises a MemoryError.
import rustynumpy as np

a = np.broadcast_to(np.array(None, dtype=object), 2**40)
try:
    a.__reduce__()
except MemoryError:
    print("ok")
