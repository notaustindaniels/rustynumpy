# np.dtype((base, other)) gives a base without a size the size of the other dtype. A sub-array of an
# empty struct counts as "without a size", too, so ((2,) elements of 0 bytes) becomes an element of
# 32 bytes. The array gets memory for shape x base, and the elements are written behind it.
import rustynumpy as np

try:
    block = np.dtype((np.dtype(({}, (2,))),
                      {'names': ['a', 'd'], 'formats': ['i8', 'i4,f8'], 'offsets': [0, 24]}))
    dtype = np.dtype((block, 4))
except (TypeError, ValueError):
    print('ok')  # refusing such a dtype would do as well
else:
    try:
        a = np.array([[1, 2], [2, 3]], dtype)
    except (TypeError, ValueError):
        pass
    else:
        assert a.nbytes == 0
    print('ok')
