# Uses freed memory. Overwriting the elements of an array of objects releases the old ones while the
# loop walks over the memory of the array, and `__del__` of an element shrinks the array. (Any
# assignment, `fill`, `put`, `out=` of a ufunc etc. does this. NumPy refuses the resize here.)
import rustynumpy as np

box = []


class Item:
    def __del__(self):
        if box:
            try:
                box.pop().resize(0)
            except (ValueError, BufferError):
                pass  # The array is in use.


box.append(np.array([Item() for i in range(1000)], dtype=object))
box[0][:] = None
print("ok")
