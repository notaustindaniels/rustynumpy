"""Names for the expressions in tests of `numpy.random`, for either library."""

import copy
import ctypes
import gc
import pickle


class BitGen(ctypes.Structure):
    """`bitgen_t` from `numpy/random/bitgen.h`."""

    _fields_ = [
        ("state", ctypes.c_void_p),
        ("next_uint64", ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_void_p)),
        ("next_uint32", ctypes.CFUNCTYPE(ctypes.c_uint32, ctypes.c_void_p)),
        ("next_double", ctypes.CFUNCTYPE(ctypes.c_double, ctypes.c_void_p)),
        ("next_raw", ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_void_p)),
    ]


def names(np):
    random = np.random
    from numpy.random import _generator, _mt19937, _pcg64, _philox, _sfc64, bit_generator, mtrand

    class Given(bit_generator.ISeedSequence):
        """A seed sequence that returns what it was given."""

        def __init__(self, value):
            self.v = value

        def generate_state(self, n, dtype=None):
            return self.v

    class Items:
        """Can be shuffled, but is no `collections.abc.Sequence`."""

        def __init__(self):
            self.items = [1, 2, 3, 4, 5]

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            return self.items[i]

        def __setitem__(self, i, value):
            self.items[i] = value

    @np.random.bit_generator.ISeedSequence.register
    class Seeds:
        """Implements the interface without being derived from it, and has no `spawn`."""

        def generate_state(self, n_words, dtype="u4"):
            return np.array(list(range(1, n_words + 1)), dtype=getattr(dtype, "__name__", dtype))

    class Sub(np.ndarray):
        pass

    class AsArray:
        """Has the method `__array__`, and items that differ from it."""

        def __init__(self, *items):
            self.items = items

        def __len__(self):
            return 1

        def __getitem__(self, i):
            return ["item"][i]

        def __array__(self, dtype=None, copy=None):
            return np.array(list(self.items), dtype=dtype)

    class Bad(np.ndarray):
        def __float__(self):
            raise TypeError("no float")

        def __int__(self):
            raise TypeError("no int")

        __index__ = __int__

    bad, bad_int = Bad((), "f8"), Bad((), "i8")
    bad[...] = bad_int[...] = 1

    def st(generator, **changes):
        """The state of a bit generator after some of its entries were set."""
        state = generator.state
        for name, value in changes.items():
            if name in state:
                state[name] = value
            else:
                state["state"][name] = value
        generator.state = state
        return generator.state

    def after(rng, *steps):
        """Run methods, given as (name, arguments...), and return what they and `rng.state` are."""
        results = []
        for name, *args in steps:
            try:
                results.append(getattr(rng, name)(*args))
            except Exception as e:
                results.append((type(e).__name__, str(e)))
        return results, getattr(rng, "bit_generator", rng.__dict__.get("x", None) if hasattr(rng, "__dict__") else None)

    def facts(function):
        return [getattr(function, name, "missing") for name in
                ("__name__", "__qualname__", "__module__", "__doc__", "__text_signature__")]

    def signature(function):
        import inspect

        return str(inspect.signature(function))

    def sorted_public(x):
        return sorted(n for n in dir(x) if not n.startswith("__pyx"))

    return {
        **{name: getattr(random, name) for name in random.__all__ if hasattr(random, name)},
        "random": random, "b": bit_generator, "G": _generator, "M": mtrand, "S": Given, "st": st,
        "E": _generator.__pyx_unpickle_Enum, "BitGenerator": bit_generator.BitGenerator,
        "g": random.Generator(random.PCG64(1)), "r": random.RandomState(1), "after": after,
        "facts": facts, "signature": signature, "sorted_public": sorted_public,
        "Items": Items, "AsArray": AsArray, "Seeds": Seeds, "Sub": Sub, "bad": bad, "bad_int": bad_int, "pickle": pickle, "copy": copy, "gc": gc,
        "modules": [bit_generator, _mt19937, _pcg64, _philox, _sfc64, _generator, mtrand],
    }
