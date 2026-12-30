# A lane conversion can remove every remaining element. Write-back can
# also change the length before the next PySequence_SetItem call.
from rustynumpy._core import _simd


def exercise(t):
    n = t.nlanes_u32
    source = []

    class Lane:
        def __index__(self):
            source.clear()
            return 42

    source.extend([Lane(), *range(1, n)])
    vec = t.load_u32(source)
    assert not source
    assert list(vec) == [42, *range(1, n)]

    # Check the index after CPython's single adjustment for negatives.
    assert vec[-n] == 42
    try:
        vec[-n - 1]
    except IndexError:
        pass
    else:
        raise AssertionError("read before the first lane")

    class Broken:
        def __index__(self):
            raise ValueError("bad lane")

    try:
        t.load_u32([Broken(), *range(1, n)])
    except ValueError as error:
        assert str(error) == "bad lane"
    else:
        raise AssertionError("conversion failure was lost")

    class Shrink(list):
        def __setitem__(self, i, value):
            super().__setitem__(i, value)
            self.clear()

    dest = Shrink(range(n))
    try:
        t.store_u32(dest, vec)
    except IndexError:
        assert not dest
    else:
        raise AssertionError("write to a removed element")

    # The second register and all possible lookup indices must fit,
    # even if the caller supplies a full register of data.
    for fn, args in (
        (t.load_u32x2, (list(range(2 * n - 1)),)),
        (t.store_u32x2, (list(range(2 * n - 1)), (vec, vec))),
        (t.lut32_u32, (list(range(31)), t.setall_u32(31))),
        (t.loadn_u32, (list(range(n)), -(2**63))),
    ):
        try:
            fn(*args)
        except ValueError:
            continue
        raise AssertionError(fn)


for target in _simd.targets.values():
    if target is not None:
        exercise(target)
print("ok")
