# dtype.__setstate__ changes the dtype object of an existing array or scalar in place. A larger item
# size makes the array read (and write, see 14) behind its memory.
import rustynumpy as np

for make, read in [(lambda: np.zeros(3, 'S1'), lambda x: x.tobytes()), (lambda: np.void(b'abc'), lambda x: x.item())]:
    x = make()
    before = read(x)
    try:
        x.dtype.__setstate__((3, '|', None, None, None, 1_000_000, 1, 0))
    except (TypeError, ValueError, RuntimeError):
        pass  # a refusal would do as well
    assert read(x) == before, len(read(x))
print('ok')
