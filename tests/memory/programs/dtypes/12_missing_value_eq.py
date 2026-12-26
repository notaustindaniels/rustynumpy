# An array of StringDType(na_object=x) compares each new element with x, which runs x.__eq__. When
# that resizes the array, the element is written to released memory.
import rustynumpy as np

class Missing:
    def __eq__(self, other):
        if armed:
            try:
                a.resize(10**5, refcheck=False)
            except (ValueError, BufferError):
                pass  # a refusal would do as well
        return self is other

armed = False
missing = Missing()
a = np.array(['x' * 50, missing, 'y'], np.dtypes.StringDType(na_object=missing))
armed = True
a[:] = ['a', 'b', 'c']
assert a[:3].tolist() == ['a', 'b', 'c'] or len(a) == 10**5
print('ok')
