# Nothing limits how deep dtypes can be nested, and most functions of the engine walk through them
# recursively without looking at the stack: comparing, hashing, casting, sorting, printing the
# buffer format and others end in a stack overflow. (repr and pickle raise a RecursionError.)
import rustynumpy as np

def nested(levels, make):
    dtype = np.dtype('i8')
    for _ in range(levels):
        dtype = make(dtype)
    return dtype

for make in lambda dtype: np.dtype([('a', dtype)]), lambda dtype: np.dtype((dtype, (1,))):
    for use in (lambda d: d == make(d), hash, lambda d: d.newbyteorder(), lambda d: np.zeros(3, d).copy(),
                lambda d: np.zeros(3, d).tolist(), lambda d: memoryview(np.zeros(3, d))):
        try:
            use(nested(100_000, make))
        except (RecursionError, TypeError, ValueError):
            pass  # a refusal, already when making the dtype for example, is the right answer
print('ok')
