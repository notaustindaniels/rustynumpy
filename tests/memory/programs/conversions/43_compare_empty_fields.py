# Wrong: "ValueError: NumPy CastRawArrays cannot do a reduction". Text fields without characters cannot
# be compared if their byte orders differ: the buffer for the converted elements has a stride of 0
# (= itemsize), which the cast takes for an attempt to write all elements to one place.
import rustynumpy as np

a = np.zeros(3, "U0,i4")
b = np.zeros(3, ">U0,i4")
assert (a == b).tolist() == [True, True, True]
assert np.strings.find(a["f0"], b["f0"]).tolist() == [0, 0, 0]
print("ok")
