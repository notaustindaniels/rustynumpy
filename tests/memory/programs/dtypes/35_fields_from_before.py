# dtype.fields is a dict that is made at the first use and kept until the dtype changes. When the
# dtype changes while the dict is being made (here by the __hash__ of a title), the dict with the old
# names is kept nevertheless: names, fields and dtype[...] disagree from then on.
import rustynumpy as np

class Title:
    def __hash__(self):
        if armed:
            dtype.names = ['new']
        return 5

armed = False
title = Title()
field = (np.dtype('i4'), 0, title)
dtype = np.dtype('V4', False, True)
dtype.__setstate__((3, '|', None, ('old',), {'old': field, title: field}, 4, 1, 0))
armed = True
dtype.fields
armed = False
name, = dtype.names
assert name in dtype.fields and dtype[name] == np.int32, (name, dict(dtype.fields))
print('ok')
