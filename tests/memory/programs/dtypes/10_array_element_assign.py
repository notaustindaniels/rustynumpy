# a[1] = (1, x) with an x whose __index__ resizes the array: the address of the element is computed
# before, and the number is written to released memory. The same for a number in an i8 array and for
# an array of StringDType.
import rustynumpy as np

class Evil:
    def __index__(self):
        try:
            a.resize(10**5, refcheck=False)
        except (ValueError, BufferError):
            pass  # a refusal would do as well
        return 7
    def __str__(self):
        self.__index__()
        return 'seven'

for dtype, value, result in [('i8,i8', lambda: (1, Evil()), (1, 7)), ('i8', Evil, 7), ('S5', Evil, b'seven'),
                             (np.dtypes.StringDType(), Evil, 'seven')]:
    a = np.zeros(3, dtype)
    a[1] = value()
    assert a.tolist()[1] == result or len(a) == 10**5, a[1]
print('ok')
