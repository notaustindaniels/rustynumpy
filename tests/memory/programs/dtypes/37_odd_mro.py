# np.dtype(cls) goes through the bases of a scalar class recursively: "from the next class in the
# mro". A metaclass can return an mro in which the class itself comes twice, and the search never
# gets further.
import rustynumpy as np

class Meta(type):
    def mro(cls):
        first, *others = type.mro(cls)
        return [first, first, *others]

for base in np.float64, np.floating, np.generic:
    cls = Meta('X', (base,), {})
    try:
        assert np.dtype(cls) == (np.float64 if base is np.float64 else np.dtype(cls))
    except (TypeError, RecursionError):
        pass
print('ok')
