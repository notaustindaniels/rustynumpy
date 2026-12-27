# cython: language_level=3
from libc.stdint cimport uint32_t, uint64_t
from cpython.pycapsule cimport PyCapsule_GetPointer
cimport numpy as np
import numpy as np
from numpy.random cimport BitGenerator, SeedSequence, bitgen_t

def inspect(BitGenerator bg, SeedSequence seed):
    assert bg._seed_seq is getattr(bg, "_seed_seq")
    assert bg.lock is getattr(bg, "lock")
    assert bg.capsule is getattr(bg, "capsule")
    assert bg._ctypes is getattr(bg, "_ctypes")
    assert bg._cffi is getattr(bg, "_cffi")
    assert seed.entropy is getattr(seed, "entropy")
    assert seed.spawn_key is getattr(seed, "spawn_key")
    assert seed.pool_size == getattr(seed, "pool_size")
    assert seed.pool is getattr(seed, "pool")
    assert seed.n_children_spawned == getattr(seed, "n_children_spawned")
    cdef bitgen_t *ptr = <bitgen_t *> PyCapsule_GetPointer(bg.capsule, "BitGenerator")
    assert ptr.state == bg._bitgen.state
    cdef np.ndarray[np.npy_uint32, ndim=1] words = seed.get_assembled_entropy()
    cdef np.ndarray[np.npy_uint32, ndim=1] result = np.zeros(seed.pool_size, dtype=np.uint32)
    seed.mix_entropy(result, words)
    np.testing.assert_array_equal(result, seed.pool)
    cdef uint64_t first, second
    cdef double sample
    with bg.lock, nogil:
        first = bg._bitgen.next_raw(bg._bitgen.state)
        second = ptr.next_raw(ptr.state)
        sample = ptr.next_double(ptr.state)
    return first, second, sample

cdef uint64_t take64(void *state) noexcept nogil:
    (<uint64_t *>state)[0] += 1
    return (<uint64_t *>state)[0]

cdef uint32_t take32(void *state) noexcept nogil:
    return <uint32_t>take64(state)

cdef double uniform(void *state) noexcept nogil:
    return take64(state) / 1024.

cdef class Counter(BitGenerator):
    cdef uint64_t current

    def __init__(self, seed=5):
        super().__init__(seed)
        self.current = seed
        self._bitgen.state = <void *>&self.current
        self._bitgen.next_raw = take64
        self._bitgen.next_uint64 = take64
        self._bitgen.next_uint32 = take32
        self._bitgen.next_double = uniform
