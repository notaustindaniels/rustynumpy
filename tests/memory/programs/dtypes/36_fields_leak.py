# If the __hash__ of a title asks for the "fields" that are just being made, they are made twice, and
# the first dict is never released.
import rustynumpy as np, sys

class Title:
    def __hash__(self):
        if armed:
            armed.pop()
            dtype.fields
        return 5

armed = []
title = Title()
counts = []
for _ in range(3):
    for _ in range(100):
        dtype = np.dtype([((title, 'a'), 'i4')])[['a']]
        armed.append(1)
        dtype.fields
        armed.clear()
    counts.append(sys.getrefcount(title))
assert counts[1] == counts[2], f'references to the title: {counts}'
print('ok')
