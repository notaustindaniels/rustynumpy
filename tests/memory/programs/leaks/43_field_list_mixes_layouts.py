# Memory: `a[key]` with a sequence of field names takes shape and strides from the array, reads
# the names from the key, and then takes the dtype from the array (index/mapping.rs,
# `field_view`). If `key.__getitem__` changes the dtype of the array, the result has 1000
# elements of 8000 bytes in 8000 bytes of memory.
import warnings
import rustynumpy as np

warnings.simplefilter("ignore")


class Key:
    def __len__(self):
        return 1

    def __getitem__(self, i):
        a.dtype = [("name", "S8000")]
        return "name"


a = np.zeros(1000, [("name", "i8")])
try:
    view = a[Key()]
    assert view[-1]["name"] in (0, b""), view[-1]["name"]
except (IndexError, RuntimeError, ValueError) as error:
    print(error)
print("ok")
