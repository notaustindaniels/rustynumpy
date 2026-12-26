# np.char.ljust and others (_vec_string) walk over the array and the arguments with raw addresses
# while the arguments are converted by Python code: here by an __index__ that resizes both arrays.
import rustynumpy as np

def shrink(array):
    try:
        array.resize(1, refcheck=False)
    except (ValueError, BufferError):
        pass  # a refusal would do as well

class Evil:
    def __index__(self):
        shrink(text)
        shrink(widths)
        return 5

text = np.array([b'abc', b'x'] * 50)
widths = np.empty(100, object)
widths[:] = [Evil() for _ in range(100)]
try:
    result = np._core.multiarray._vec_string(text, 'S5', 'ljust', (widths,))
except (TypeError, ValueError, RuntimeError):
    pass  # the elements that are gone may count as None
else:
    assert {text.strip() for text in result.tolist()} <= {b'abc', b'x', b''}, result
print('ok')
