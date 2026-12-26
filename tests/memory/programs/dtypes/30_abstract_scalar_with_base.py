# A class can derive from an abstract scalar type of NumPy and from a type of Python. Its instances
# are "scalars", but none of the kinds that item() and format() of the port know: they panic. (With
# NumPy these two work, but nbytes, itemsize and x[()] are segmentation faults.)
import rustynumpy as np

failed = False
for base, value in (int, 5), (float, 1.5), (str, 'x'), (tuple, (1,)):
    x = type('X', (np.generic, base), {})(value)
    for use in lambda: x.item(), lambda: format(x, ''), lambda: x.nbytes, lambda: x.itemsize, lambda: x[()]:
        try:
            use()
        except Exception:
            pass  # any normal exception or result would do
        except BaseException as error:
            print(type(error).__name__, error)
            failed = True
if failed:
    raise SystemExit(1)
print('ok')
