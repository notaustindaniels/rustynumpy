"""Another thread changes arrays while an operation goes on without the interpreter lock."""

import sys
import threading
import time
import warnings

import rustynumpy as np

warnings.simplefilter("ignore")
sys.setswitchinterval(1e-5)
SIZE = 200_000

OPERATIONS = [
    lambda: a + 1,
    lambda: np.add(a, a, out=a),
    lambda: np.sqrt(a),
    lambda: a.sum(),
    lambda: a.reshape(-1, 10).max(axis=0) if a.size % 10 == 0 else None,
    lambda: np.sort(a),
    lambda: a.argsort(),
    lambda: a.searchsorted(a[::100]),
    lambda: a.copy(),
    lambda: a.astype("f4"),
    lambda: a.take([0, 1, 2]),
    lambda: a[::-1].copy(),
    lambda: a[np.arange(1000)],
    lambda: a[a > 5],
    lambda: np.dot(a, a),
    lambda: np.concatenate([a, a]),
    lambda: a.fill(3),
    lambda: a.cumsum(),
    lambda: np.convolve(a[:50], a),
    lambda: np.where(a > 3, a, 0),
    lambda: a.tobytes(),
    lambda: np.count_nonzero(a),
    lambda: np.einsum("i,i", a, a),
    lambda: np.random.default_rng(1).random(out=a),
    lambda: np.random.default_rng(1).shuffle(a),
    lambda: np.fft.fft(a[:1000]),
    lambda: list(np.nditer(a, ["external_loop", "buffered"], op_dtypes=["f4"], casting="same_kind")),
]
CHANGES = [
    lambda: a.resize(SIZE + 10_000, refcheck=False),
    lambda: a.resize(SIZE, refcheck=False),
    lambda: a.resize(1000, refcheck=False),
    lambda: a.__setstate__(state),
    lambda: setattr(a, "shape", (10, -1)),
    lambda: setattr(a, "shape", (-1,)),
    lambda: setattr(a, "dtype", "i8"),
    lambda: setattr(a, "dtype", "f8"),
]

a = np.zeros(SIZE)
state = np.ones(SIZE).__reduce__()[2]
end = time.monotonic() + 5
errors = []


def change():
    i = 0
    while time.monotonic() < end and not errors:
        i += 1
        try:
            CHANGES[i * 7 % len(CHANGES)]()
        except (AttributeError, TypeError, ValueError):
            pass
        time.sleep(1e-4)


def operate(start):
    i = start
    while time.monotonic() < end and not errors:
        i += 1
        try:
            OPERATIONS[i % len(OPERATIONS)]()
        except (IndexError, RuntimeError, TypeError, ValueError):
            pass  # The parts of an operation have found different shapes.
        except BaseException as error:
            errors.append(error)


threads = [threading.Thread(target=change)] + [threading.Thread(target=operate, args=(7 * i,)) for i in range(3)]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
assert not errors, errors
print("ok")
