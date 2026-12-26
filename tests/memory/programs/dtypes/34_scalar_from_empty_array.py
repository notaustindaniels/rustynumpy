# The scalar of a structured dtype with objects is unpickled from an array, whose first element is
# copied. That the array has an element is not checked: for these two the address is behind their
# memory, and what is found there is taken for the address of an object.
import rustynumpy as np

dtype = np.dtype([('a', 'O')])
view = np.zeros(0, [('x', 'V100'), ('y', dtype)])['y']
shrunk = np.zeros(3, dtype)
shrunk.resize(0, refcheck=False)
for empty in view, shrunk:
    try:
        x = np._core.multiarray.scalar(dtype, empty)
    except (TypeError, ValueError, RuntimeError, IndexError):
        continue  # the right answer
    raise SystemExit(f'the element of an array without elements is {x}')
print('ok')
