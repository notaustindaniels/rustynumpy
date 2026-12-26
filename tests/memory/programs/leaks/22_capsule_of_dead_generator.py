# Memory: `bit_generator.capsule` contains an address inside the bit generator, but does not
# keep it alive (random/bitgens.rs, `init_base`: a capsule without destructor or reference).
# `np.random.Generator` copies the functions from there, after checking just the name.
import threading
import rustynumpy as np


class Wrapper:
    """A bit generator that hands out the capsule of another one, but does not keep that."""

    def __init__(self):
        self.capsule = np.random.PCG64(1).capsule
        self.lock = threading.Lock()


wrapper = Wrapper()
try:
    value = np.random.Generator(wrapper).random()
    assert value == np.random.Generator(np.random.PCG64(1)).random(), value
except ValueError as error:
    print(error)
print("ok")
