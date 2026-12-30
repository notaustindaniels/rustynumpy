# Keep a shared middle node alive across reclamation of the outer layers.
import gc
import threading
import rustynumpy as np


def exercise():
    dtype = np.dtype("i4")
    for i in range(12000):
        dtype = np.dtype((dtype, (1,)))
        if i == 5999:
            middle = dtype
    flipped = dtype.newbyteorder()
    assert flipped != dtype
    restored = flipped.newbyteorder()
    assert dtype == restored and hash(dtype) == hash(restored)
    assert dtype.base.shape == (1,) and dtype.subdtype[0] is dtype.base
    assert np.can_cast(restored, dtype, casting="no")
    try:
        np.empty(1, dtype)
    except (ValueError, RecursionError):
        pass
    else:
        raise AssertionError("too many dimensions for array storage")
    del dtype, flipped, restored
    gc.collect()
    for _ in range(6000):
        middle = middle.base
    assert middle == np.dtype("i4")
    done.append(True)


done = []
threading.stack_size(1024 * 1024)
thread = threading.Thread(target=exercise)
thread.start()
thread.join()
assert done == [True]
print("ok")
