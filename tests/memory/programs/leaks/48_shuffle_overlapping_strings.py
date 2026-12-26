# Memory: the same as 47 for strings. An element of a StringDType array owns its text if this
# is longer than 15 bytes (core/src/vstring/element.rs). When the bytes of an element are
# copied over another one, the text has two owners, and is released twice.
import warnings
import rustynumpy as np

warnings.simplefilter("ignore")
a = np.array([c * 100 for c in "abcdefghij"], np.dtypes.StringDType())
rows = a.reshape(5, 2)
rows.strides = (16, 16)  # a[0:2], a[1:3], a[2:4], ...
try:
    np.random.default_rng(1).shuffle(rows)
except ValueError as error:
    print(error)
assert all(text == text[0] * 100 for text in a.tolist()), a
a[:] = "something else"
print("ok")
