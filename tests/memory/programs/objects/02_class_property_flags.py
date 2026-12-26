# An object whose `__class__` is a property makes `==` of flags read behind the object
# (array/flags.rs, flags_of).
import rustynumpy as np

flags = np.zeros(3).flags

class Other:
    __slots__ = ()
    __class__ = property(lambda self: type(flags))

assert (flags == Other()) is False
assert (flags != Other()) is True
print("ok")
