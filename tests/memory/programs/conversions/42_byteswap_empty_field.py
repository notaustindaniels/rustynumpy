# Panics: "assertion failed: step != 0". `byteswap` of a structured array with a text field without
# characters. It swaps the characters of each element in steps of the itemsize, which is 0.
import rustynumpy as np

a = np.zeros(3, "U0,U2")
assert (a.byteswap() == a).all()
a[0].byteswap()
print("ok")
