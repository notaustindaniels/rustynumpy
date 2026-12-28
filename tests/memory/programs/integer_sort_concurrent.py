"""The scalar sort must never give changeable keys to Rust's slice sort."""

import os
import platform
import threading
import time

# Exercise the scalar fallback even on hosts with vector sorting kernels.
if platform.machine().lower() in {"x86_64", "amd64"}:
    os.environ["NPY_DISABLE_CPU_FEATURES"] = "X86_V3"

import rustynumpy as np


def exercise(dtype):
    ordered = np.arange(80_000).astype(dtype)
    keys = np.random.default_rng(109).permutation(ordered)
    backwards = keys[::-1].copy()
    array = keys.copy()
    stop = threading.Event()
    ready = threading.Event()

    def change():
        while not stop.is_set():
            array[:] = backwards
            ready.set()
            array[:] = keys

    thread = threading.Thread(target=change)
    thread.start()
    try:
        assert ready.wait(10)
        end = time.monotonic() + 1
        while time.monotonic() < end:
            array.sort()
            array.sort(kind="stable")
            # Datetimes use a full sort to implement partition.
            array.partition(len(array) // 3)
    finally:
        stop.set()
        thread.join()

    # The writes above race, so only check the order with a known input.
    array[:] = keys
    array.sort()
    assert np.array_equal(array, ordered)


for dtype in ("i8", "u4", "M8[s]"):
    exercise(dtype)
print("ok")
