# Memory: `a == b` compares structured arrays field by field, with the list of fields from the
# beginning (array/compare.rs, `compare_void` and `field_view`). `__eq__` of the object in the
# first field can exchange the memory and the dtype of the array. The second field, of 500
# bytes, is then read from an array that has just one byte.
import rustynumpy as np


class Item:
    def __eq__(self, other):
        try:
            a.__setstate__((1, (1,), np.dtype("S1"), False, b"x"))
        except ValueError as error:  # the array is in use
            print(error)
        return True


a = np.zeros(1, [("item", object), ("text", "S500")])
a["item"] = Item()
b = a.copy()
try:
    result = a == b
    assert result.tolist() == [True], result
except (IndexError, RuntimeError, TypeError, ValueError) as error:
    print(error)
print("ok")
