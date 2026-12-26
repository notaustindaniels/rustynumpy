# Titles of fields can be any objects. Comparing two dtypes runs their __eq__, which here renames the
# fields: "names = ..." replaces the engine dtype inside the object and releases the old one at once,
# while the comparison is still reading it. The same in np.can_cast, astype, view and np.array.
import rustynumpy as np

class Title:
    def __eq__(self, other):
        for dtype in d1, d2:
            dtype.names = [name + 'x' for name in dtype.names]
        return True
    __hash__ = None

def make():
    return np.dtype({'names': ['a', 'b'], 'formats': ['i4', 'i4'], 'titles': [Title(), Title()]})

for use in (lambda: d1 == d2, lambda: np.can_cast(d1, d2, 'equiv'), lambda: np.zeros(3, d1).astype(d2),
            lambda: np.zeros(3, d1).view(d2), lambda: np.array(np.zeros(3, d1), d2)):
    d1, d2 = make(), make()
    use()
    assert len(d1.names) == 2 and d1.itemsize == 8
print('ok')
