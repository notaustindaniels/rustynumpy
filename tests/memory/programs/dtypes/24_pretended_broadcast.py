# The same as 22 for np.broadcast (where NumPy has the mistake, too) and in the module for random
# numbers.
import rustynumpy as np

def pretend(cls):
    class Fake:
        __slots__ = ()
        __class__ = cls
    return Fake()

for use in (lambda: np.random.default_rng(pretend(np.random.RandomState)),
            lambda: np.broadcast(pretend(np.broadcast), 1)):
    try:
        use()
    except (TypeError, ValueError, AttributeError):
        pass  # the right answer; np.broadcast could also take it for any object
print('ok')
