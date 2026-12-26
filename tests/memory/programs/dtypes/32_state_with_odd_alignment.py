# A state made by hand gives raw bytes an alignment. Two results that should have the same dtype do
# not compare as equal then, which an assertion of the engine does not expect.
import rustynumpy as np

dtype = np.dtype('V8', False, True)
dtype.__setstate__((3, '|', None, None, None, 3, 2, 0))
a = np.zeros(3, dtype)
for use in np.dot, np.convolve:
    try:
        use(a, a)
    except (TypeError, ValueError):
        pass  # the right answer
    except BaseException as error:
        print(type(error).__name__, error)
        raise SystemExit(1)
print('ok')
