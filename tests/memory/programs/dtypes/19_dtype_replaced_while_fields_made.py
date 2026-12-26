# dtype.fields puts the titles into a dict, which runs their __hash__. When that renames the fields,
# the list of fields that is being walked over is released.
import rustynumpy as np

class Title:
    def __hash__(self):
        if armed:
            dtype.names = [name + 'x' for name in dtype.names]
        return 5

armed = False
dtype = np.dtype({'names': ['a', 'b', 'c'], 'formats': ['i4'] * 3, 'titles': [Title(), None, None]})
dtype = dtype[['a', 'b', 'c']]  # a copy whose "fields" have not been made yet
armed = True
fields = dtype.fields
armed = False
assert len(fields) == 4 and len(dtype.names) == 3
print('ok')
