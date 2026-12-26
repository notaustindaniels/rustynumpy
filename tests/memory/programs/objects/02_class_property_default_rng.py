# The same for np.random.default_rng, which reads the bit generator of a RandomState
# (random/generator.rs, state).
import rustynumpy as np

class Other:
    __slots__ = ()
    __class__ = property(lambda self: np.random.RandomState)

try:
    np.random.default_rng(Other())
except (TypeError, AttributeError):
    print("ok")
