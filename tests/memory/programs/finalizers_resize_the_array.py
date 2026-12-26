"""An array gets smaller, and the elements that are released then change it once more."""

import rustynumpy as np


class Element:
    def __del__(self):
        change()


def nothing():
    pass


def resize(size, refcheck):
    def change():
        global change
        change = nothing
        # The caller may be the only one that has the array.
        a = arrays[0] if refcheck is False else arrays.pop()
        try:
            a.resize(size, refcheck=refcheck)
        except ValueError:
            pass

    return change


change = nothing
for shape in (500,), (10, 5), (0,), (2000,):
    for size in 0, 10, 499, 500, 501, 5000:
        for refcheck in True, False:
            for use in (
                lambda: arrays[0].resize(shape),
                lambda: arrays[0].resize(shape, refcheck=False),
                lambda: arrays[0].fill(None),
                lambda: arrays[0].__setitem__(..., 1),
                lambda: arrays[0].__setstate__(np.zeros(3).__reduce__()[2]),
                lambda: arrays[0].sort(),
                lambda: arrays[0].__delitem__(0),
                lambda: np.copyto(arrays[0], 5),
                lambda: np.add(1, 2, out=arrays[0]),
            ):
                arrays = [np.empty(1000, object)]
                arrays[0][:] = 0
                arrays[0][700] = arrays[0][999] = Element()
                other = arrays[0].view() if size == 10 else None
                change = resize(size, refcheck)
                try:
                    use()
                except (TypeError, ValueError):
                    pass
                change = nothing
                for a in arrays:
                    assert a.size == len(a.ravel().tolist())
                    a[...] = 1
                    assert a.sum() == a.size
                if other is not None:
                    assert other.size == 1000
                    other[...] = 2
                    assert other.sum() == 2000
print("ok")
