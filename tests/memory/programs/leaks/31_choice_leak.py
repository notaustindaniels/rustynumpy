# Leak: `RandomState.choice(n, size, replace=False)` leaves an int behind each time
# (random/sampling.rs). `PySlice::new` of PyO3 0.30.1 makes three ints for
# `slice(start, stop, step)` and does not give them back.
import tracemalloc
import rustynumpy as np

state = np.random.RandomState(1)


def calls():
    for _ in range(5000):
        state.choice(1000, 300, False)
    return tracemalloc.get_traced_memory()[0]


tracemalloc.start()
calls()
before = calls()
grown = calls() - before
# There are 28 bytes in an int. Something else can be allocated once, at any time.
assert grown < 60_000, f"{grown} bytes are left after 5000 calls"
print("ok")
