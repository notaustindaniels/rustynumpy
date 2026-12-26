# unpackbits() and packbits() visit every lane of an array although the lanes are empty, and there can be 2**62.
import faulthandler

import rustynumpy as np

faulthandler.dump_traceback_later(20, exit=True)
a = np.zeros((0, 2**62), "u1")
assert np.unpackbits(a, axis=0).shape == (0, 2**62)
assert np.unpackbits(np.zeros((2**62, 0), "u1"), axis=1).shape == (2**62, 0)
assert np.packbits(np.zeros((2**62, 0), "u1"), axis=1).shape == (2**62, 0)
print("ok")
