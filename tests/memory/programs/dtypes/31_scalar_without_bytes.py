# The function that unpickles scalars, called with a structured dtype of 0 bytes and no value. It
# makes a value of one byte for it, which panics in the engine.
import rustynumpy as np

for spec in [], [('a', 'V0')], [('a', 'i8', (0,))]:
    dtype = np.dtype(spec)
    try:
        x = np._core.multiarray.scalar(dtype)
        assert type(x) is np.void and x.dtype.names == dtype.names
    except (TypeError, ValueError):
        pass  # a refusal would do as well
    except BaseException as error:
        print(type(error).__name__, error)
        raise SystemExit(1)
print('ok')
