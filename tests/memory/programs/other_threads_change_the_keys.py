"""Another thread changes the numbers while they are sorted, searched and selected."""

import threading
import time

import rustynumpy as np

SIZE = 20_000
rng = np.random.default_rng(1)
arrays = [
    (rng.random(SIZE) * 100).astype(dtype)
    for dtype in ("f8", "f4", "f2", "i8", "u4", "i2", "u1", "?", "c16", "M8[s]", "S3", "U2")
]
for a in arrays[:3]:
    a[::50] = np.nan  # Another algorithm takes care of these.
KINDS = ["quicksort", "heapsort", "stable"]
OPERATIONS = [
    *(lambda a, kind=kind: a.argsort(kind=kind) for kind in KINDS),
    lambda a: a.argpartition(SIZE // 3),
    lambda a: a.argpartition([5, SIZE // 2, SIZE - 1]),
    lambda a: np.lexsort((a, a[::-1])),
    lambda a: np.argsort(a[::2], kind="stable"),
    lambda a: a.argmax(keepdims=True),
]
IN_PLACE = [
    *(lambda a, kind=kind: a.sort(kind=kind) for kind in KINDS),
    lambda a: a.partition(SIZE // 3),
    lambda a: a[::2].sort(),
    lambda a: np.searchsorted(a, a[:500]),
    lambda a: np.unique(a),
]
end = time.monotonic() + 8
errors = []


def change():
    others = [a[rng.permutation(SIZE)] for a in arrays]
    while time.monotonic() < end and not errors:
        for a, other in zip(arrays, others):
            a[:] = other
            a[: SIZE // 2] = other[SIZE // 2 :]


def operate(start):
    i = start
    try:
        while time.monotonic() < end and not errors:
            i += 1
            a = arrays[i % len(arrays)]
            found = OPERATIONS[i % len(OPERATIONS)](a)
            assert found.min() >= 0 and found.max() < SIZE
            IN_PLACE[i % len(IN_PLACE)](a)
    except BaseException as error:
        errors.append(error)


threads = [threading.Thread(target=change)] + [threading.Thread(target=operate, args=(35 * i,)) for i in range(3)]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
assert not errors, errors
print("ok")
