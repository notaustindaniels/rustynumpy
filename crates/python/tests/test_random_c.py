"""What C code uses of the bit generators, references, memory and threads."""

import ctypes
import gc
import random as python_random
import sys
import threading
import weakref

import pytest

from conftest import compiled, real

compiled("numpy.random")
import numpy.random as random  # noqa: E402

from random_setup import BitGen  # noqa: E402

ENGINES = ["PCG64", "PCG64DXSM", "MT19937", "Philox", "SFC64"]


def bitgen(generator):
    pointer = ctypes.pythonapi.PyCapsule_GetPointer
    pointer.restype, pointer.argtypes = ctypes.c_void_p, [ctypes.py_object, ctypes.c_char_p]
    return BitGen.from_address(pointer(generator.capsule, b"BitGenerator"))


@pytest.mark.parametrize("engine", ENGINES)
def test_capsule(engine):
    """The numbers from the functions in the capsule are those that methods see."""
    generator = getattr(random, engine)(5)
    c = bitgen(generator)
    names = ["next_uint32", "next_uint64", "next_double", "next_raw", "next_uint32"]
    got = [getattr(c, name)(c.state) for name in names * 3]
    source = f"""(lambda ctypes, B: (lambda g: (lambda c: [getattr(c, n)(c.state) for n in {names * 3}])(
        B.from_address(ctypes.cast(id(g.capsule), ctypes.POINTER(ctypes.c_void_p))[2])))(np.random.{engine}(5)))(
        __import__("ctypes"), __import__("random_setup").BitGen)"""
    assert got == real(source)
    # The state is shared with the object.
    other = getattr(random, engine)(5)
    other.state = generator.state
    assert c.next_raw(c.state) == other.random_raw()
    assert generator.random_raw() == other.random_raw()


@pytest.mark.parametrize("engine", ENGINES)
def test_ctypes(engine):
    generator, same = getattr(random, engine)(5), getattr(random, engine)(5)
    interface, c = generator.ctypes, bitgen(same)
    assert interface is generator.ctypes
    assert type(interface).__name__ == "interface"
    assert interface.state_address == interface.state.value == bitgen(generator).state
    assert ctypes.cast(interface.bit_generator, ctypes.c_void_p).value == ctypes.addressof(bitgen(generator))
    for name in ["next_uint64", "next_uint32", "next_double"] * 3:
        assert getattr(interface, name)(interface.state) == getattr(c, name)(c.state)


def test_references():
    """Nothing keeps generators alive, not even cycles through instances of subclasses."""

    class Sub(random.Generator):
        pass

    class SubState(random.RandomState):
        pass

    class SubBits(random.PCG64):
        pass

    class SubSeed(random.SeedSequence):
        pass

    for make in (lambda: Sub(SubBits(SubSeed(5))), lambda: SubState(SubBits(1)), lambda: SubBits(2), lambda: SubSeed(3)):
        made = make()
        made.itself = made
        getattr(made, "ctypes", None)
        getattr(made, "capsule", None)
        getattr(made, "lock", None)
        died = weakref.ref(made)
        del made
        gc.collect()
        assert died() is None
    bits = random.PCG64(1)
    before = sys.getrefcount(bits)
    rng = random.Generator(bits)
    kept = sys.getrefcount(bits)
    rng.random(5), rng.bit_generator, rng.__reduce__(), str(rng)
    assert sys.getrefcount(bits) == kept > before
    del rng
    assert sys.getrefcount(bits) == before


def test_memory():
    """Repeated calls, also failing ones, do not leave anything behind."""
    np = __import__("conftest").np()
    rng, state = random.default_rng(1), random.RandomState(1)
    objects = [object() for _ in range(5)]
    calls = []
    for g in (rng, state):
        calls += [
            lambda g=g: g.normal([1.0, 2.0], 1, size=(3, 2)),
            lambda g=g: g.normal(),
            lambda g=g: g.binomial([5, 6], 0.5),
            lambda g=g: g.multinomial(5, [0.5, 0.5]),
            lambda g=g: g.dirichlet([1, 2], size=3),
            lambda g=g: g.hypergeometric([5, 6], 5, 3),
            lambda g=g: g.uniform([1], [2]),
            lambda g=g: g.triangular([1], 2, 3),
            lambda g=g: g.choice(10, 3, False, [0.1] * 10),
            lambda g=g: g.permutation(objects),
            lambda g=g: g.shuffle(objects),
            lambda g=g: g.bytes(100),
            lambda g=g: g.normal(1, -1),
            lambda g=g: g.normal("a"),
            lambda g=g: g.normal(size="a"),
            lambda g=g: g.beta(),
            lambda g=g: g.beta(1, 2, x=3),
            lambda g=g: g.shuffle(3),
            lambda g=g: g.choice(3, p=[1, 2, 3]),
            lambda g=g: g.multinomial(5, [2, 3]),
        ]
    calls += [
        lambda: rng.integers([1, 2], [5, 6], dtype="u1"),
        lambda: rng.permuted(np.array(objects, dtype="O")),
        lambda: rng.spawn(3),
        lambda: random.default_rng([1, 2, 3]).bit_generator.state,
        lambda: random.RandomState([1, 2]).get_state(),
        lambda: random.SeedSequence([1, 2], spawn_key=(1,)).spawn(2)[1].generate_state(4),
    ]
    for engine in ENGINES:
        make = getattr(random, engine)
        calls += [
            lambda make=make: setattr(make(2), "state", make(3).state),
            lambda make=make: setattr(make(2), "state", 3),
            lambda make=make: make(2).ctypes,
            lambda make=make: make(2).capsule,
            lambda make=make: make(2).random_raw(4),
            lambda make=make: make("a"),
            lambda make=make: make(2).__reduce__(),
        ]
        if engine != "SFC64":
            calls.append(lambda make=make: make(2).jumped())

    def repeat(call, n):
        for _ in range(n):
            try:
                call()
            except (TypeError, ValueError):
                pass

    for i, call in enumerate(calls):
        repeat(call, 20)
        counts, grown = sorted(map(sys.getrefcount, objects)), []
        # The interpreter's own caches grow now and then. What a call leaks is there every time.
        for _ in range(3):
            gc.collect()
            before = sys.getallocatedblocks()
            repeat(call, 100)
            gc.collect()
            grown.append(sys.getallocatedblocks() - before)
        assert min(grown) < 50, i
        assert sorted(map(sys.getrefcount, objects)) == counts, i


def test_threads():
    """Several threads that share a generator draw every number once."""
    rng, alone = random.Generator(random.PCG64(3)), random.Generator(random.PCG64(3))
    found = []

    def draw():
        for _ in range(200):
            found.append(rng.random(50).tolist())

    threads = [threading.Thread(target=draw) for _ in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    want = alone.random(6 * 200 * 50).tolist()
    assert sorted(x for part in found for x in part) == sorted(want)


def test_lock():
    """Draws wait for the lock, which is the one of the bit generator."""
    bits = random.PCG64(3)
    rng = random.Generator(bits)
    done = []
    with bits.lock:
        thread = threading.Thread(target=lambda: done.append(rng.random()))
        thread.start()
        thread.join(0.1)
        assert not done
    thread.join()
    assert len(done) == 1
    # The thread that holds the lock can still draw.
    with bits.lock:
        assert 0 <= rng.random() < 1


def test_call_in_a_draw():
    """Python code that runs in the middle of a call can use the generator too."""
    rng = random.Generator(random.PCG64(3))
    state = random.RandomState(3)

    class Size:
        def __init__(self, g):
            self.g = g

        def __index__(self):
            self.g.binomial(100, 0.3, size=3)
            self.g.normal(size=3)
            return 4

    for g in (rng, state):
        assert g.binomial(100, 0.3, size=Size(g)).shape == (4,)
        assert g.normal(size=Size(g)).shape == (4,)
        assert g.multinomial(100, [0.3, 0.7], size=Size(g)).shape == (4, 2)


def test_state_set_in_a_shuffle():
    """Items that change the generator during a shuffle."""
    bits = random.MT19937(3)
    rng = random.Generator(bits)

    class Items(list):
        def __setitem__(self, i, value):
            bits.state = random.MT19937(python_random.Random(i).getrandbits(30)).state
            rng.random(3)
            super().__setitem__(i, value)

    items = Items(range(50))
    rng.shuffle(items)
    assert sorted(items) == list(range(50))


def test_warning_location():
    """Warnings point to the line that called the method."""
    items = {0: 1, 1: 2, 2: 3}
    for g in (random.default_rng(1), random.RandomState(1)):
        with pytest.warns(UserWarning, match="you are shuffling a 'dict'") as caught:
            g.shuffle(items)
        assert caught[0].filename == __file__
