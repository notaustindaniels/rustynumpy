# A state made by hand can give a dtype any size up to 2**63 - 1, but the limit that everything else
# relies on is 2**31 - 1. Sizes that are computed from it overflow.
import rustynumpy as np

failed = False
dtype = np.dtype('V8', False, True)
try:
    dtype.__setstate__((3, '|', None, None, None, 2**62, 1, 0))
except (TypeError, ValueError):
    pass  # the right answer
else:
    for use in lambda: np.dtype((dtype, 2)), lambda: np.zeros(0, dtype).astype('U'):
        try:
            use()
        except (TypeError, ValueError, MemoryError):
            pass
        except BaseException as error:
            print(type(error).__name__, error)
            failed = True
if failed:
    raise SystemExit(1)
print('ok')
