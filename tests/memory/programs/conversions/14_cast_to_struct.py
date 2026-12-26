# Uses an object that was released: a cast from `object` to a structured dtype converts the object once
# for each field. The first conversion removes it from the array, which held the only reference.
import rustynumpy as np


class Item:
    __slots__ = ()

    def __int__(self):
        a[0] = None
        return 1


a = np.array([Item()], dtype=object)
try:
    result = a.astype("i4,i4").tolist()
except (TypeError, ValueError):
    pass
else:
    assert result == [(1, 1)]
print("ok")
