# Overflow in the step from one inner list to the next (array/convert.rs nested_list). No memory is read
# there, since the array is empty. (A panic with overflow checks; harmless in a release build.)
import warnings
import rustynumpy as np

warnings.simplefilter("ignore", DeprecationWarning)
a = np.empty((2, 3, 0), object)
a.strides = (16, -2**63, -2**63)
assert a.tolist() == [[[], [], []], [[], [], []]]
print("ok")
